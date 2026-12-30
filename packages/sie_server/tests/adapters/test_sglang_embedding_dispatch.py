"""SGLangEmbeddingAdapter can let the worker keep several batches in flight, with metering still exact."""

from __future__ import annotations

import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from huggingface_hub import constants
from sie_server.adapters.sglang import embedding
from sie_server.adapters.sglang.embedding import SGLangEmbeddingAdapter
from sie_server.core.inference_output import EncodeOutput
from sie_server.core.loader import load_model_config
from sie_server.core.tokenizer import load_tokenizer
from sie_server.core.worker.model_worker import _dispatch_width
from sie_server.types.inputs import Item
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
_REVISION = "0123456789abcdef0123456789abcdef01234567"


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


def _tokenizer() -> PreTrainedTokenizerFast:
    vocabulary = Tokenizer(WordLevel({"[UNK]": 0, "a": 1, "b": 2, "</s>": 3}, unk_token="[UNK]"))  # noqa: S106
    vocabulary.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=vocabulary, eos_token="</s>")  # noqa: S106


def _snapshot(cache: Path) -> Path:
    return cache / "models--org--model" / "snapshots" / _REVISION


def test_a_downloaded_tokenizer_loads_without_asking_the_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path)
    _tokenizer().save_pretrained(snapshot)
    (snapshot / "config.json").write_text('{"model_type": "mistral"}')
    monkeypatch.setenv("SIE_LOCAL_CACHE", str(tmp_path))
    asked: list[Any] = []

    def refuse(_socket: socket.socket, address: Any) -> None:
        asked.append(address)
        raise ConnectionRefusedError

    monkeypatch.setattr(socket.socket, "connect", refuse)
    adapter = SGLangEmbeddingAdapter("org/model", revision=_REVISION)
    output = EncodeOutput(dense=None, batch_size=1)

    adapter._stamp_input_token_counts(output, ["a b"], [0], 1)

    assert output.extra["input_token_counts"] == [2]
    assert asked == []


@pytest.mark.parametrize("cache", [".", "link"])
def test_the_eos_token_loads_without_asking_the_hub_and_leaves_the_ref_the_engine_needs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cache: str
) -> None:
    _tokenizer().save_pretrained(_snapshot(tmp_path))
    (_snapshot(tmp_path) / "config.json").write_text('{"model_type": "mistral"}')
    (tmp_path / "link").symlink_to(tmp_path)
    monkeypatch.setenv("SIE_LOCAL_CACHE", str(tmp_path / cache))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    asked: list[Any] = []

    def refuse(_socket: socket.socket, address: Any) -> None:
        asked.append(address)
        raise ConnectionRefusedError

    monkeypatch.setattr(socket.socket, "connect", refuse)

    assert SGLangEmbeddingAdapter("org/model", revision=_REVISION)._resolve_eos_token() == "</s>"

    assert (tmp_path / "models--org--model" / "refs" / "main").read_text() == _REVISION
    assert asked == []


@pytest.mark.parametrize(
    "state", ["no snapshot", "refs/main without files", "refs/main at an older commit", "another cache for the engine"]
)
def test_the_eos_token_loads_by_the_hub_id_without_a_revision_when_the_engine_would_not_read_the_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, state: str
) -> None:
    if state != "no snapshot":
        _tokenizer().save_pretrained(_snapshot(tmp_path))
        (_snapshot(tmp_path) / "config.json").write_text('{"model_type": "mistral"}')
    if state.startswith("refs/main"):
        refs = tmp_path / "models--org--model" / "refs"
        refs.mkdir()
        (refs / "main").write_text("f" * 40)
    if state == "refs/main at an older commit":
        _tokenizer().save_pretrained(_snapshot(tmp_path).with_name("f" * 40))
    engine_cache = tmp_path / "engine" if state == "another cache for the engine" else tmp_path
    monkeypatch.setenv("SIE_LOCAL_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(engine_cache))
    load = MagicMock(return_value=_tokenizer())
    monkeypatch.setattr(embedding, "load_tokenizer", load)
    adapter = SGLangEmbeddingAdapter("org/model", revision=_REVISION, trust_remote_code=True)

    assert adapter._resolve_eos_token() == "</s>"
    load.assert_called_once_with("org/model", trust_remote_code=True)


def _tokenizer_with_template(template: str) -> PreTrainedTokenizerFast:
    vocabulary = Tokenizer(WordLevel({"[UNK]": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4}, unk_token="[UNK]"))  # noqa: S106
    vocabulary.pre_tokenizer = Whitespace()
    vocabulary.add_special_tokens(["<s>", "</s>"])
    vocabulary.post_processor = TemplateProcessing(single=template, special_tokens=[("<s>", 1), ("</s>", 2)])
    return PreTrainedTokenizerFast(tokenizer_object=vocabulary, bos_token="<s>", eos_token="</s>")  # noqa: S106


@pytest.mark.parametrize("template", ["<s> $A", "<s> $A </s>"])
def test_the_appended_eos_token_is_counted_once(monkeypatch: pytest.MonkeyPatch, template: str) -> None:
    monkeypatch.setattr(embedding, "load_tokenizer", lambda *_, **__: _tokenizer_with_template(template))
    adapter = SGLangEmbeddingAdapter("org/model", append_eos=True)
    adapter._eos_token = adapter._resolve_eos_token()
    texts = adapter._format_texts([Item(text="a b"), Item(text="a </s>")], None, is_query=False)
    output = EncodeOutput(dense=None, batch_size=2)

    adapter._stamp_input_token_counts(output, texts, [0, 1], 2)

    assert output.extra["input_token_counts"] == [4, 4]


def test_the_eos_token_of_the_template_is_counted_when_none_was_appended(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embedding, "load_tokenizer", lambda *_, **__: _tokenizer_with_template("<s> $A </s>"))
    adapter = SGLangEmbeddingAdapter("org/model", append_eos=True)
    adapter._eos_token = ""
    texts = adapter._format_texts([Item(text="a b")], None, is_query=False)
    output = EncodeOutput(dense=None, batch_size=1)

    adapter._stamp_input_token_counts(output, texts, [0], 1)

    assert output.extra["input_token_counts"] == [4]


@pytest.mark.model
@pytest.mark.parametrize(
    "name",
    [
        "Linq-AI-Research__Linq-Embed-Mistral",
        "Salesforce__SFR-Embedding-2_R",
        "Salesforce__SFR-Embedding-Mistral",
        "intfloat__e5-mistral-7b-instruct",
    ],
)
def test_the_count_is_bos_text_and_one_eos_token(name: str) -> None:
    config = load_model_config(_MODELS_DIR / f"{name}.yaml")
    adapter = SGLangEmbeddingAdapter(config.hf_id, revision=config.hf_revision, append_eos=True)
    adapter._eos_token = "</s>"  # noqa: S105
    texts = ["Which planet is the largest?", "Melyik a legnagyobb bolygó? 木星", "a </s>", "word " * 300]
    output = EncodeOutput(dense=None, batch_size=len(texts))

    sent = adapter._format_texts([Item(text=text) for text in texts], None, is_query=False)
    adapter._stamp_input_token_counts(output, sent, list(range(len(texts))), len(texts))

    own = load_tokenizer(config.hf_id, revision=config.hf_revision)
    expected = [
        [own.bos_token_id, *own(text, add_special_tokens=False)["input_ids"], own.eos_token_id] for text in texts
    ]
    assert output.extra["input_token_counts"] == [len(ids) for ids in expected]


def test_a_tokenizer_without_a_vocabulary_counts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    vocabulary = Tokenizer(BPE())
    vocabulary.add_special_tokens(["<s>"])
    vocabulary.post_processor = TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    empty = PreTrainedTokenizerFast(tokenizer_object=vocabulary)
    monkeypatch.setattr(embedding, "load_tokenizer", lambda *_, **__: empty)
    output = EncodeOutput(dense=None, batch_size=1)

    SGLangEmbeddingAdapter("org/model")._stamp_input_token_counts(output, ["a b"], [0], 1)

    assert output.extra == {}


@pytest.mark.parametrize(
    "found",
    [
        (),
        ("config.json", "tokenizer.json"),
        ("config.json", "tokenizer_config.json"),
        ("tokenizer.json", "tokenizer_config.json"),
    ],
)
def test_an_incomplete_download_loads_by_the_hub_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, found: tuple[str, ...]
) -> None:
    for name in found:
        _snapshot(tmp_path).mkdir(parents=True, exist_ok=True)
        (_snapshot(tmp_path) / name).write_text("{}")
    monkeypatch.setenv("SIE_LOCAL_CACHE", str(tmp_path))
    loaded: list[tuple[str, str | None]] = []

    def load(source: Any, *, revision: str | None, **_: Any) -> Any:
        loaded.append((str(source), revision))
        return MagicMock()

    monkeypatch.setattr(embedding, "load_tokenizer", load)

    SGLangEmbeddingAdapter("org/model", revision=_REVISION)._load_served_tokenizer()

    assert loaded == [("org/model", _REVISION)]


@pytest.mark.parametrize("fault", ["its remote code is missing", "it has no vocabulary"])
def test_a_downloaded_tokenizer_that_does_not_load_is_loaded_by_the_hub_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture, fault: str
) -> None:
    snapshot = _snapshot(tmp_path)
    if fault == "it has no vocabulary":
        PreTrainedTokenizerFast(tokenizer_object=Tokenizer(BPE())).save_pretrained(snapshot)
    else:
        _tokenizer().save_pretrained(snapshot)
        config = json.loads((snapshot / "tokenizer_config.json").read_text())
        config["tokenizer_class"] = "RemoteTokenizer"
        config["auto_map"] = {"AutoTokenizer": [None, "tokenization_remote.RemoteTokenizer"]}
        (snapshot / "tokenizer_config.json").write_text(json.dumps(config))
    (snapshot / "config.json").write_text('{"model_type": "mistral"}')
    monkeypatch.setenv("SIE_LOCAL_CACHE", str(tmp_path))
    load_from_files = embedding.load_tokenizer
    loaded: list[tuple[str, str | None, bool]] = []

    def load(source: Any, *, revision: str | None, **options: Any) -> Any:
        loaded.append((str(source), revision, options["trust_remote_code"]))
        return _tokenizer() if source == "org/model" else load_from_files(source, revision=revision, **options)

    monkeypatch.setattr(embedding, "load_tokenizer", load)
    adapter = SGLangEmbeddingAdapter("org/model", revision=_REVISION, trust_remote_code=True)
    output = EncodeOutput(dense=None, batch_size=1)

    adapter._stamp_input_token_counts(output, ["a b"], [0], 1)

    assert output.extra["input_token_counts"] == [2]
    assert loaded == [(str(snapshot), _REVISION, True), ("org/model", _REVISION, True)]
    assert "could not load the downloaded tokenizer of org/model" in caplog.text


@pytest.mark.parametrize("revision", [None, "main", "v1.0"])
def test_a_model_without_a_fixed_commit_loads_by_the_hub_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, revision: str | None
) -> None:
    _tokenizer().save_pretrained(_snapshot(tmp_path))
    (_snapshot(tmp_path) / "config.json").write_text('{"model_type": "mistral"}')
    refs = tmp_path / "models--org--model" / "refs"
    refs.mkdir()
    (refs / (revision or "main")).write_text(_REVISION)
    monkeypatch.setenv("SIE_LOCAL_CACHE", str(tmp_path))
    load = MagicMock()
    monkeypatch.setattr(embedding, "load_tokenizer", load)

    SGLangEmbeddingAdapter("org/model", revision=revision)._load_served_tokenizer()

    assert [(call.args, call.kwargs["revision"]) for call in load.call_args_list] == [(("org/model",), revision)]


def test_a_model_in_a_local_folder_loads_its_own_tokenizer(tmp_path: Path) -> None:
    _tokenizer().save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text('{"model_type": "mistral"}')

    tokenizer = SGLangEmbeddingAdapter(str(tmp_path), revision=_REVISION)._load_served_tokenizer()

    assert tokenizer.eos_token == "</s>"  # noqa: S105
