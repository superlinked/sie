"""SGLangEmbeddingAdapter can let the worker keep several batches in flight, with metering still exact."""

from __future__ import annotations

import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from sie_server.adapters.sglang import embedding
from sie_server.adapters.sglang.embedding import SGLangEmbeddingAdapter
from sie_server.core.inference_output import EncodeOutput
from sie_server.core.loader import load_model_config
from sie_server.core.worker.model_worker import _dispatch_width
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def test_one_batch_at_a_time_unless_a_profile_asks() -> None:
    adapter = SGLangEmbeddingAdapter("test-model")
    assert adapter.max_concurrent_dispatch() == 1
    assert _dispatch_width(adapter) == 1


def test_qwen3_embedding_4b_keeps_four_batches_in_flight() -> None:
    loadtime = load_model_config(_MODELS_DIR / "Qwen__Qwen3-Embedding-4B.yaml").resolve_profile("default").loadtime
    assert loadtime["max_concurrent_dispatch"] == 4
    adapter = SGLangEmbeddingAdapter("Qwen/Qwen3-Embedding-4B", **loadtime)
    assert _dispatch_width(adapter) == 4


def test_lora_selected_per_request_keeps_the_declared_width() -> None:
    adapter = SGLangEmbeddingAdapter(
        "test-model", max_concurrent_dispatch=4, max_loras_per_batch=3, lora_paths={"legal": "org/legal-lora"}
    )
    assert adapter.max_loras_per_batch() == 3
    assert _dispatch_width(adapter) == 4


@pytest.mark.parametrize("value", [0, -1, True, 2.0, "4"])
def test_invalid_dispatch_width_is_rejected(value: Any) -> None:
    with pytest.raises(ValueError, match="max_concurrent_dispatch"):
        SGLangEmbeddingAdapter("test-model", max_concurrent_dispatch=value)


class _NonReentrantTokenizer:
    """Fails like a fast tokenizer ("Already borrowed") when two threads use it at once."""

    def __init__(self) -> None:
        self._busy = threading.Lock()

    def __call__(self, texts: list[str], **_: Any) -> dict[str, list[list[int]]]:
        if not self._busy.acquire(blocking=False):
            msg = "Already borrowed"
            raise RuntimeError(msg)
        try:
            time.sleep(0.002)
            return {"input_ids": [[0] * len(text.split()) for text in texts]}
        finally:
            self._busy.release()


def test_concurrent_batches_are_all_metered() -> None:
    adapter = SGLangEmbeddingAdapter("test-model", max_concurrent_dispatch=4)
    adapter._metering_tokenizer_obj = _NonReentrantTokenizer()
    adapter._metering_tokenizer_loaded = True

    def stamp(k: int) -> list[int] | None:
        output = EncodeOutput(dense=None, batch_size=2)
        adapter._stamp_input_token_counts(output, ["a b", "c d e" * (k % 3 + 1)], [0, 1], 2)
        return output.extra.get("input_token_counts")

    with ThreadPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(stamp, range(64)))
    assert all(found is not None for found in counts)


def test_a_downloaded_tokenizer_loads_without_asking_the_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    revision = "0123456789abcdef0123456789abcdef01234567"
    snapshot = tmp_path / "models--org--model" / "snapshots" / revision
    vocabulary = Tokenizer(WordLevel({"[UNK]": 0, "a": 1, "b": 2, "</s>": 3}, unk_token="[UNK]"))  # noqa: S106
    vocabulary.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=vocabulary, eos_token="</s>").save_pretrained(snapshot)  # noqa: S106
    (snapshot / "config.json").write_text('{"model_type": "mistral"}')
    monkeypatch.setenv("SIE_LOCAL_CACHE", str(tmp_path))
    asked: list[Any] = []

    def refuse(_socket: socket.socket, address: Any) -> None:
        asked.append(address)
        raise ConnectionRefusedError

    monkeypatch.setattr(socket.socket, "connect", refuse)
    adapter = SGLangEmbeddingAdapter("org/model", revision=revision)
    output = EncodeOutput(dense=None, batch_size=1)

    adapter._stamp_input_token_counts(output, ["a b"], [0], 1)

    assert output.extra["input_token_counts"] == [2]
    assert adapter._resolve_eos_token() == "</s>"
    assert asked == []


def test_a_tokenizer_without_a_vocabulary_counts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(BPE()))
    monkeypatch.setattr(embedding, "load_tokenizer", lambda *_, **__: empty)
    output = EncodeOutput(dense=None, batch_size=1)

    SGLangEmbeddingAdapter("org/model")._stamp_input_token_counts(output, ["a b"], [0], 1)

    assert output.extra == {}


@pytest.mark.parametrize("missing", ["tokenizer.json", "tokenizer_config.json"])
def test_an_incomplete_download_loads_by_the_hub_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: str
) -> None:
    revision = "0123456789abcdef0123456789abcdef01234567"
    snapshot = tmp_path / "models--org--model" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    for name in {"config.json", "tokenizer.json", "tokenizer_config.json"} - {missing}:
        (snapshot / name).write_text("{}")
    monkeypatch.setenv("SIE_LOCAL_CACHE", str(tmp_path))
    loaded: list[tuple[str, str | None]] = []

    def load(source: Any, *, revision: str | None, **_: Any) -> Any:
        loaded.append((str(source), revision))
        return MagicMock()

    monkeypatch.setattr(embedding, "load_tokenizer", load)

    SGLangEmbeddingAdapter("org/model", revision=revision)._load_served_tokenizer()

    assert loaded == [("org/model", revision)]
