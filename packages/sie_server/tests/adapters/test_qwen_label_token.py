"""The in-process label-token adapter's LoRA slots, leases and shared forwards, against a recording engine."""

import asyncio
import contextlib
import itertools
import json
import math
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import msgpack
import pytest
import safetensors
import sie_server.adapters
import torch
import yaml
from fastapi import FastAPI
from safetensors import safe_open
from safetensors.torch import save_file
from sie_server.adapters import _qwen3_5_fast as fast
from sie_server.adapters.decision import qwen_label_token
from sie_server.adapters.decision.qwen_label_token import QwenLabelTokenAdapter
from sie_server.adapters.lora import LoraUnavailableError
from sie_server.api import decisions, systemone
from sie_server.config.engine import EngineConfig
from sie_server.config.model import ModelConfig
from sie_server.core.loader import reject_unknown_loadtime_options
from sie_server.core.model_loader import LoadedLora, LoadedModel
from sie_server.core.registry import ModelRegistry
from sie_server.core.worker import ModelWorker, WorkerConfig
from sie_server.core.worker.model_worker import _per_request_lora_limit
from sie_server.ipc_types import ExtractBatchItem, ProcessExtractBatchRequest
from sie_server.queue_executor import QueueExecutor
from sie_server.types.inputs import InvalidInputError, Item
from sie_server.types.responses import ErrorCode
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.utils._python_dispatch import TorchDispatchMode

MODELS = Path(__file__).resolve().parents[2] / "models"
TEMPLATE = "Message: {text}\nLabel:"
LABELS = {"spam": " SPAM", "harassment": " HARASS"}
WORDS = ["Message", ":", "Label", "x", "buy", "cheap", "watches", "now", "you", "are", "awful", "hello", "fine"]
SCHEMA = {"q0": {"type": "noul", "name": "spam"}, "q1": {"type": "noul", "name": "harassment"}}
HIDDEN = 4
TWO_LORAS = {"linear": "fp8_triton", "lora_paths": {"a": "acme/a", "b": "acme/b"}}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("label-token-fast") / "checkpoint"
    path.mkdir()
    vocab = {"[UNK]": 0, **{word: index + 1 for index, word in enumerate(WORDS)}}
    for token in ("SPAM", "HARASS", "NONE", "VIOLENT"):
        vocab[token] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]"})
    )
    return path


class Model:
    """Slot bookkeeping of ``_qwen3_5_fast.Model``: what was read and which slot holds it."""

    def __init__(self, directory, label_ids, device, linear):
        self.label_ids, self.linear = tuple(label_ids), linear
        self.head = torch.zeros(len(label_ids), HIDDEN)
        self.placed: dict[int, str] = {}
        self.heads: dict[int, torch.Tensor | None] = {}

    def enable_lora(self, slots, rank):
        self.slots, self.rank = slots, rank
        return 1000

    def read_lora(self, directory):
        return directory.name

    def place_lora(self, slot, blocks, head=None):
        self.placed[slot] = blocks
        self.heads[slot] = head
        return 1


class Engine:
    """Label logits that show each row's tokens and slot; records every forward it runs."""

    def __init__(self, model):
        self.m = model
        self.calls: list[tuple[list[list[int]], list[int] | None]] = []
        self.refreshed: list[int] = []
        self.hold: threading.Event | None = None
        self.entered = threading.Event()

    def prime(self, tokens):
        self.primed = tokens

    def set_prefix(self, ids):
        self.prefix = list(ids)

    def refresh_prefix(self, slot):
        self.refreshed.append(slot)

    def run_exact(self, rows, adapters=None):
        self.calls.append(([list(row) for row in rows], None if adapters is None else list(adapters)))
        self.entered.set()
        if self.hold is not None:
            self.hold.wait(5)
        logits = torch.zeros(len(rows), len(self.m.label_ids))
        for index, row in enumerate(rows):
            slot = -1 if adapters is None else adapters[index]
            logits[index, 0] = (slot + 2) * 0.5
            logits[index, 1] = len(row) * 0.1
        return logits


class Stream:
    def __init__(self, device=None):
        pass

    def wait_stream(self, other):
        pass

    def synchronize(self):
        pass


@pytest.fixture
def cuda_free(monkeypatch, checkpoint):
    monkeypatch.setattr(fast, "Model", Model)
    monkeypatch.setattr(fast, "Engine", Engine)
    monkeypatch.setattr(qwen_label_token, "resolve_checkpoint", lambda *args, **kwargs: checkpoint)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())


def loaded(checkpoint, tmp_path, loras=("a", "b", "c"), **options):
    sources = {}
    for name in loras:
        sources[name] = tmp_path / name
        sources[name].mkdir(exist_ok=True)
        with_weights(sources[name])
    adapter = QwenLabelTokenAdapter(
        str(checkpoint),
        prompt_template=TEMPLATE,
        linear="fp8_triton",
        lora_paths={name: str(path) for name, path in sources.items()},
        **{"labels": LABELS, "none_label": " NONE", **options},
    )
    adapter.load("cuda:0")
    adapter._engine.calls.clear()
    adapter._engine.entered.clear()
    return adapter, adapter._engine, sources


def wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


def attach(adapter, sources, *names):
    for name in names:
        adapter.load_lora(name, source=adapter.fetch_lora(name))


def score(adapter, texts, lora=None):
    options = None if lora is None else {"lora": lora}
    return adapter.extract([Item(text=text) for text in texts], output_schema=SCHEMA, options=options).data


def _groups(texts_by_lora):
    return [
        {
            "items": [Item(text=text) for text in texts],
            "labels": None,
            "output_schema": SCHEMA,
            "instruction": None,
            "options": {"lora": lora} if lora is not None else None,
        }
        for lora, texts in texts_by_lora
    ]


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"linear": "fp8"}, "linear"),
        ({"linear": "fp8_triton", "lora_paths": {"a": "acme/a"}, "max_loaded_loras": 257}, "max_loaded_loras"),
        ({"linear": "fp8_triton", "lora_paths": {"a b": "acme/a"}}, "served names"),
        ({"linear": "fp8_triton", "lora_paths": {"a": "b", "b": "acme/b"}}, "shadow"),
        ({"preload_loras": []}, "nonempty lora_paths"),
        ({**TWO_LORAS, "preload_loras": "a"}, "list of declared served names"),
        ({**TWO_LORAS, "preload_loras": ["a", "a"]}, "unique names"),
        ({**TWO_LORAS, "preload_loras": ["c"]}, "declared in lora_paths"),
        ({**TWO_LORAS, "preload_loras": ["a", "b"], "max_loaded_loras": 1}, "SIE_MAX_LORAS_PER_MODEL"),
        ({**TWO_LORAS, "preload_loras": ["a"], "max_loaded_loras": 1}, "at least one slot"),
        ({"max_seq_length": 512, "max_forward_tokens": 256}, "max_forward_tokens"),
        ({"calibration": {"spam": {"scale": 0}}}, "needs a scale in"),
        ({"calibration": {"spam": {"scale": 1.0, "bias": float("nan")}}}, "needs a scale in"),
        ({"calibration": {"spam": {"shift": 1.0}}}, "needs a scale in"),
        ({"calibration": {"spam": {"scale": 1e-50}}}, "needs a scale in"),
        ({"calibration": {"spam": {"scale": 1e39}}}, "needs a scale in"),
        ({"calibration": {"spam": {"scale": 3e38, "bias": -3e38}}}, "needs a scale in"),
        ({"calibration": {"spam": {"bias": -1e39}}}, "needs a scale in"),
        ({"calibration": {"spam": {"bias": 1e-50}}}, "float32"),
        ({"max_forward_tokens": 2048, "graph_tokens": [128, 4096]}, "graph_tokens"),
        ({"graph_tokens": [0, 128]}, "graph_tokens"),
        ({"graph_tokens": [128.0]}, "graph_tokens"),
        ({"graph_tokens": [512], "allow_eager_rows": "yes"}, "allow_eager_rows"),
    ],
)
def test_invalid_configuration_fails_before_the_engine_starts(options, match):
    with pytest.raises(ValueError, match=match):
        QwenLabelTokenAdapter("acme/policy", prompt_template=TEMPLATE, labels=LABELS, none_label=" NONE", **options)


def test_softmax_scoring_needs_a_second_label_token():
    with pytest.raises(ValueError, match="at least two label tokens"):
        QwenLabelTokenAdapter("acme/policy", prompt_template=TEMPLATE, labels={"spam": " SPAM"}, none_label=None)


def test_a_profile_may_declare_every_option():
    reject_unknown_loadtime_options(
        QwenLabelTokenAdapter,
        {
            "prompt_template": TEMPLATE,
            "labels": LABELS,
            "none_label": " NONE",
            "scoring": "sigmoid",
            "calibration": {"spam": {"scale": 1.0, "bias": 0.0}},
            "linear": "fp8_triton",
            "max_prompt_tokens": 96,
            "max_seq_length": 512,
            "max_forward_tokens": 2048,
            "reuse_prefix": True,
            "graph_tokens": [128, 256],
            "allow_eager_rows": False,
            "lora_paths": {"a": "acme/policy-a"},
            "lora_revisions": {"acme/policy-a": "a" * 40},
            "preload_loras": ["a"],
            "max_loaded_loras": 16,
            "lora_rank": 8,
        },
        model_name="acme/policy-classifier",
    )


def test_a_batch_may_mix_every_slot_and_the_base_model(cuda_free, checkpoint, tmp_path):
    adapter, _, _ = loaded(checkpoint, tmp_path, max_loaded_loras=4)

    assert _per_request_lora_limit(adapter) == 5
    assert adapter.extract_groups_share_one_call()
    assert adapter.extract_items_share_batches()
    assert adapter.lora_runtime_config().max_loaded == 4


def test_sixty_four_resident_adapters_share_one_forward_with_the_base_model(cuda_free, checkpoint, tmp_path):
    names = [f"p{index}" for index in range(65)]
    adapter, engine, sources = loaded(checkpoint, tmp_path, loras=names, max_loaded_loras=64)
    attach(adapter, sources, *names[:64])
    texts_by_lora = [(name, ["hello"]) for name in names[:64]] + [(None, ["fine"])]

    adapter.prime_extract_groups(_groups(texts_by_lora))

    assert sorted(adapter._lora_slots.values()) == list(range(64))
    assert _per_request_lora_limit(adapter) == 65
    assert len(engine.calls) == 1
    assert sorted(engine.calls[0][1]) == [-1, *range(64)]
    with pytest.raises(ValueError, match="full"):
        attach(adapter, sources, names[64])


def test_a_cut_prompt_keeps_the_template_after_the_text(cuda_free, checkpoint, tmp_path):
    adapter, engine, _ = loaded(checkpoint, tmp_path, loras=(), max_prompt_tokens=6, reuse_prefix=False)

    score(adapter, ["buy cheap watches now you are awful"])

    vocab = adapter._tokenizer.get_vocab()
    assert engine.calls[-1][0][0] == [vocab[word] for word in ("Message", ":", "buy", "cheap", "Label", ":")]


@pytest.mark.parametrize("limit", [2, 3, 4])
def test_max_prompt_tokens_must_hold_the_template_and_some_text(cuda_free, checkpoint, tmp_path, limit):
    with pytest.raises(ValueError, match="whole prompt template"):
        loaded(checkpoint, tmp_path, loras=(), max_prompt_tokens=limit, reuse_prefix=False)


def test_the_smallest_prompt_budget_keeps_one_token_of_text(cuda_free, checkpoint, tmp_path):
    adapter, engine, _ = loaded(checkpoint, tmp_path, loras=(), max_prompt_tokens=5, reuse_prefix=False)

    score(adapter, ["buy cheap watches now"])

    vocab = adapter._tokenizer.get_vocab()
    assert engine.calls[-1][0][0] == [vocab[word] for word in ("Message", ":", "buy", "Label", ":")]


def test_a_model_without_loras_selects_none_per_request(cuda_free, checkpoint, tmp_path):
    adapter, _, _ = loaded(checkpoint, tmp_path, loras=())

    assert not adapter.supports_lora()
    assert _per_request_lora_limit(adapter) is None
    assert adapter.lora_runtime_config() is None
    with pytest.raises(InvalidInputError):
        score(adapter, ["hello"], lora="a")


def test_each_call_scores_every_row_with_its_own_slot(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    attach(adapter, sources, "a", "b")
    slot_b = adapter._lora_slots[str(sources["b"])]

    with_b = score(adapter, ["buy cheap watches now", "hello"], lora="b")
    base = score(adapter, ["buy cheap watches now", "hello"])

    assert [adapters for _, adapters in engine.calls] == [[slot_b, slot_b], None]
    assert with_b != base
    assert engine.refreshed == sorted(adapter._lora_slots.values())


def test_a_mixed_batch_is_scored_in_one_forward_with_each_rows_slot(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    attach(adapter, sources, "a", "b")
    texts_by_lora = [("a", ["buy cheap watches now", "hello"]), ("b", ["you are awful"]), (None, ["fine"])]
    solo = [adapter.extract(**group).data for group in _groups(texts_by_lora)]
    engine.calls.clear()

    groups = _groups(texts_by_lora)
    adapter.prime_extract_groups(groups)

    assert len(engine.calls) == 1
    slots = adapter._lora_slots
    assert sorted(engine.calls[0][1]) == sorted([slots[str(sources["a"])]] * 2 + [slots[str(sources["b"])], -1])
    assert [adapter.extract(**group).data for group in groups] == solo
    assert len(engine.calls) == 1
    assert [adapter.extract(**group).data for group in groups] == solo
    assert len(engine.calls) == 4


def test_a_group_whose_lora_is_not_resident_is_left_to_its_own_call(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    attach(adapter, sources, "a", "b")
    groups = _groups([("a", ["hello"]), ("b", ["fine"]), ("c", ["late"]), ("unknown", ["x"])])

    adapter.prime_extract_groups(groups)

    assert len(engine.calls) == 1
    assert len(engine.calls[0][0]) == 2
    with pytest.raises(LoraUnavailableError):
        adapter.extract(**groups[2])
    with pytest.raises(InvalidInputError):
        adapter.extract(**groups[3])


def test_rows_run_by_length_group_then_slot_and_return_in_request_order(cuda_free, checkpoint, tmp_path):
    adapter, engine, _ = loaded(checkpoint, tmp_path)
    rows = [[1] * 5, [2] * 40, [3] * 7, [4] * 20, [5] * 6]
    slots = [2, 0, 1, 2, -1]

    logits = adapter.label_logits(rows, slots)

    ran, ran_slots = engine.calls[0]
    keys = [(-fast.group_of(len(row)), slot, -len(row)) for row, slot in zip(ran, ran_slots, strict=True)]
    assert keys == sorted(keys)
    assert logits[:, 1].tolist() == pytest.approx([len(row) * 0.1 for row in rows])
    assert logits[:, 0].tolist() == pytest.approx([(slot + 2) * 0.5 for slot in slots])


def test_forwards_hold_at_most_max_forward_tokens(cuda_free, checkpoint, tmp_path):
    adapter, engine, _ = loaded(checkpoint, tmp_path, max_seq_length=64, max_forward_tokens=64)

    adapter.label_logits([[1] * 30] * 5)

    assert [sum(map(len, rows)) for rows, _ in engine.calls] == [60, 60, 30]


def test_loading_fills_the_lowest_free_slot_and_refuses_when_full(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path, max_loaded_loras=2)

    attach(adapter, sources, "a", "b")
    with pytest.raises(ValueError, match="full"):
        attach(adapter, sources, "c")
    adapter.unload_lora("a")
    attach(adapter, sources, "c")
    attach(adapter, sources, "c")

    assert adapter._lora_slots == {str(sources["c"]): 0, str(sources["b"]): 1}
    assert engine.m.placed == {0: "c", 1: "b"}
    assert adapter.load_lora("b", source=str(sources["b"])) == 1000


def test_an_adapter_head_must_cover_the_models_labels(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    order = list(reversed(adapter._label_ids))
    weight = torch.arange(len(order) * HIDDEN, dtype=torch.float32).reshape(len(order), HIDDEN)
    torch.save({"weight": weight}, sources["a"] / "head.pt")
    (sources["a"] / "label_tokens.json").write_text(json.dumps({"label_token_ids": order}))
    torch.save({"weight": weight[:2]}, sources["b"] / "head.pt")
    (sources["b"] / "label_tokens.json").write_text(json.dumps({"label_token_ids": order[:2]}))

    attach(adapter, sources, "a")
    with pytest.raises(ValueError, match="labels"):
        attach(adapter, sources, "b")

    assert torch.equal(engine.m.heads[0], weight.flip(0))


@pytest.mark.parametrize("present", ["head.pt", "label_tokens.json"])
def test_an_adapter_head_needs_both_of_its_files(cuda_free, checkpoint, tmp_path, present):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    order = list(adapter._label_ids)
    if present == "head.pt":
        torch.save({"weight": torch.zeros(len(order), HIDDEN)}, sources["a"] / "head.pt")
    else:
        (sources["a"] / "label_tokens.json").write_text(json.dumps({"label_token_ids": order}))

    with pytest.raises(ValueError, match=r"head\.pt needs its label_tokens\.json"):
        attach(adapter, sources, "a")
    assert adapter._lora_slots == {}
    assert engine.m.placed == {}


def test_a_lora_is_fetched_with_its_head_and_scoring_config_at_its_revision(
    cuda_free, checkpoint, tmp_path, monkeypatch
):
    adapter, _, sources = loaded(checkpoint, tmp_path)
    fetched = []

    def resolve(source, revision=None, *, optional=()):
        fetched.append((source, revision, optional))
        return sources["a"]

    monkeypatch.setattr(qwen_label_token, "resolve_lora_source", resolve)

    adapter._lora_revisions[str(sources["a"])] = "a" * 40
    assert adapter.fetch_lora("a") == str(sources["a"])
    assert fetched == [(str(sources["a"]), "a" * 40, ("head.pt", "label_tokens.json", "decision_config.json"))]


def test_eviction_waits_for_calls_that_hold_the_lora_and_refuses_new_ones(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    attach(adapter, sources, "a")
    engine.hold = threading.Event()
    serving = threading.Thread(target=score, args=(adapter, ["hello"], "a"))
    serving.start()
    assert engine.entered.wait(5)
    evicting = threading.Thread(target=adapter.unload_lora, args=("a",))
    evicting.start()
    try:
        assert wait_until(lambda: str(sources["a"]) in adapter._draining)
        with pytest.raises(LoraUnavailableError):
            adapter.set_active_lora("a")
        assert evicting.is_alive()
    finally:
        engine.hold.set()
    serving.join(5)
    evicting.join(5)

    assert not evicting.is_alive()
    assert adapter._lora_slots == {}
    with pytest.raises(LoraUnavailableError):
        score(adapter, ["hello"], lora="a")


def test_a_load_during_an_eviction_waits_and_attaches_the_lora_again(cuda_free, checkpoint, tmp_path, monkeypatch):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    attach(adapter, sources, "a")
    engine.hold = threading.Event()
    serving = threading.Thread(target=score, args=(adapter, ["hello"], "a"))
    serving.start()
    assert engine.entered.wait(5)
    evicting = threading.Thread(target=adapter.unload_lora, args=("a",))
    evicting.start()
    loading = threading.Thread(target=attach, args=(adapter, sources, "a"))
    blocked = threading.Event()
    wait_for = adapter._lora_lock.wait_for

    def watched_wait_for(predicate, timeout=None):
        if threading.current_thread() is loading and not predicate():
            blocked.set()
        return wait_for(predicate, timeout)

    monkeypatch.setattr(adapter._lora_lock, "wait_for", watched_wait_for)
    try:
        assert wait_until(lambda: str(sources["a"]) in adapter._draining)
        loading.start()
        assert blocked.wait(5)
        assert loading.is_alive()
    finally:
        engine.hold.set()
    for thread in (serving, evicting, loading):
        thread.join(5)

    assert not loading.is_alive()
    assert str(sources["a"]) in adapter._lora_slots
    assert score(adapter, ["hello"], lora="a")


@pytest.mark.parametrize("revision", ["b" * 40, "A" * 40], ids=["other", "uppercase"])
def test_load_refuses_a_revision_other_than_the_pin_with_a_prefetched_source(
    cuda_free, checkpoint, tmp_path, monkeypatch, revision
):
    adapter, _, sources = loaded(checkpoint, tmp_path)
    monkeypatch.setattr(
        qwen_label_token, "resolve_lora_source", lambda source, revision=None, *, optional=(): sources["a"]
    )
    adapter._lora_revisions[str(sources["a"])] = "a" * 40
    source = adapter.fetch_lora("a")

    with pytest.raises(ValueError, match="revision differs"):
        adapter.fetch_lora("a", revision)
    with pytest.raises(ValueError, match="revision differs"):
        adapter.load_lora("a", revision, source=source)
    assert adapter._lora_slots == {}
    adapter.load_lora("a", "a" * 40, source=source)
    assert str(sources["a"]) in adapter._lora_slots


def test_load_refuses_a_source_that_is_not_the_fetched_directory(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path)

    with pytest.raises(ValueError, match="fetched"):
        adapter.load_lora("a", source=str(sources["a"]))
    adapter.fetch_lora("b")
    with pytest.raises(ValueError, match="fetched"):
        adapter.load_lora("a", source=str(sources["b"]))
    assert adapter._lora_slots == {}
    assert engine.m.placed == {}
    adapter.load_lora("a", source=adapter.fetch_lora("a"))
    assert str(sources["a"]) in adapter._lora_slots


def test_a_second_fetch_replaces_the_directory_a_load_accepts(cuda_free, checkpoint, tmp_path, monkeypatch):
    adapter, _, sources = loaded(checkpoint, tmp_path)
    first = adapter.fetch_lora("a")
    moved = tmp_path / "moved"
    shutil.copytree(sources["a"], moved)
    monkeypatch.setattr(qwen_label_token, "resolve_lora_source", lambda source, revision=None, *, optional=(): moved)
    second = adapter.fetch_lora("a")

    assert second != first
    with pytest.raises(ValueError, match="fetched"):
        adapter.load_lora("a", source=first)
    assert adapter._lora_slots == {}
    adapter.load_lora("a", source=second)
    assert str(sources["a"]) in adapter._lora_slots


def test_an_attach_uses_the_files_fetch_read_not_what_the_directory_holds_now(
    cuda_free, checkpoint, tmp_path, monkeypatch
):
    # The registry fetches, evicts to make room, then attaches; an operator overwriting the directory in
    # between must not fail this attach (the eviction already happened) or change what attaches.
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    source = adapter.fetch_lora("a")
    (sources["a"] / "head.pt").write_bytes(b"overwritten after the fetch")

    def refuse(directory):
        raise AssertionError("the attach re-read the adapter weights")

    monkeypatch.setattr(engine.m, "read_lora", refuse)
    adapter.load_lora("a", source=source)

    slot = adapter._lora_slots[str(sources["a"])]
    assert engine.m.placed[slot] == "a"
    assert engine.m.heads[slot] is None


def test_an_attach_uses_the_staged_label_head_not_the_overwritten_one(cuda_free, checkpoint, tmp_path, monkeypatch):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    # Give the adapter its own head files so fetch stages a reordered label head.
    order = list(reversed(adapter._label_ids))
    weight = torch.arange(len(order) * HIDDEN, dtype=torch.float32).reshape(len(order), HIDDEN)
    torch.save({"weight": weight}, sources["a"] / "head.pt")
    (sources["a"] / "label_tokens.json").write_text(json.dumps({"label_token_ids": order}))
    source = adapter.fetch_lora("a")
    staged_head = adapter._lora_staged[str(sources["a"])].head
    assert staged_head is not None
    # Overwrite the head after the fetch; the attach must keep the staged rows.
    torch.save({"weight": weight + 1}, sources["a"] / "head.pt")

    def refuse(directory):
        raise AssertionError("the attach re-read the adapter weights")

    monkeypatch.setattr(engine.m, "read_lora", refuse)
    adapter.load_lora("a", source=source)

    slot = adapter._lora_slots[str(sources["a"])]
    assert engine.m.placed[slot] == "a"
    assert torch.equal(engine.m.heads[slot], staged_head)


def test_discarding_a_fetched_source_forgets_it(cuda_free, checkpoint, tmp_path):
    adapter, _, sources = loaded(checkpoint, tmp_path)
    source = adapter.fetch_lora("a")
    adapter.discard_lora_source("a")

    assert "a" not in adapter._lora_staged
    assert str(sources["a"]) not in adapter._lora_staged
    with pytest.raises(ValueError, match="fetched"):
        adapter.load_lora("a", source=source)
    assert adapter._lora_slots == {}


def test_a_preload_attach_reads_its_config_and_head_from_one_directory_read(
    cuda_free, checkpoint, tmp_path, monkeypatch
):
    # The preload fetch only validates the config before the engine exists. If the directory is replaced
    # before the base model finishes loading, attach must re-read config and head from the same read.
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    probe, _, _ = loaded(checkpoint, probe_dir)
    order = list(reversed(probe._label_ids))
    weight = torch.arange(len(order) * HIDDEN, dtype=torch.float32).reshape(len(order), HIDDEN)
    source = tmp_path / "preload"
    source.mkdir()
    with_weights(source)
    original_engine = fast.Engine

    def engine_after_directory_change(model):
        torch.save({"weight": weight}, source / "head.pt")
        (source / "label_tokens.json").write_text(json.dumps({"label_token_ids": order}))
        return original_engine(model)

    monkeypatch.setattr(fast, "Engine", engine_after_directory_change)
    preloaded = QwenLabelTokenAdapter(
        str(checkpoint),
        prompt_template=TEMPLATE,
        linear="fp8_triton",
        lora_paths={"a": str(source)},
        preload_loras=["a"],
        labels=LABELS,
        none_label=" NONE",
    )
    preloaded.load("cuda:0")

    slot = preloaded._lora_slots[str(source)]
    assert torch.equal(preloaded._engine.m.heads[slot], weight.flip(0))


def test_unloading_the_model_forgets_staged_lora_sources(cuda_free, checkpoint, tmp_path):
    adapter, _, sources = loaded(checkpoint, tmp_path)
    with_head(adapter, sources["a"])
    adapter.fetch_lora("a")
    assert str(sources["a"]) in adapter._lora_staged
    assert adapter._lora_staged[str(sources["a"])].head is not None

    adapter.unload()

    assert adapter._lora_staged == {}
    assert adapter._lora_fetched == {}


@pytest.mark.parametrize("pin", ["main", "a" * 39, "g" * 40, "A" * 40, 7])
def test_construction_refuses_a_pin_that_is_not_an_immutable_commit(checkpoint, tmp_path, pin):
    with pytest.raises(ValueError, match="40-hex"):
        QwenLabelTokenAdapter(
            str(checkpoint),
            prompt_template=TEMPLATE,
            labels=LABELS,
            none_label=" NONE",
            linear="fp8_triton",
            lora_paths={"a": str(tmp_path)},
            lora_revisions={str(tmp_path): pin},
        )


def test_loading_a_lora_needs_the_model_loaded(checkpoint, tmp_path):
    adapter = QwenLabelTokenAdapter(
        str(checkpoint),
        prompt_template=TEMPLATE,
        labels=LABELS,
        none_label=" NONE",
        linear="fp8_triton",
        lora_paths={"a": str(tmp_path)},
    )

    with pytest.raises(RuntimeError):
        adapter.load_lora("a", source=str(tmp_path))


def test_an_eviction_that_times_out_leaves_the_lora_selectable(cuda_free, checkpoint, tmp_path, monkeypatch):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    attach(adapter, sources, "a")
    monkeypatch.setattr(qwen_label_token, "_DRAIN_S", 0.05)
    engine.hold = threading.Event()
    serving = threading.Thread(target=score, args=(adapter, ["hello"], "a"))
    serving.start()
    assert engine.entered.wait(5)

    with pytest.raises(TimeoutError):
        adapter.unload_lora("a")
    engine.hold.set()
    serving.join(5)

    adapter.set_active_lora("a")
    assert score(adapter, ["hello"], lora="a")


def test_a_second_eviction_of_a_draining_lora_is_refused(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    attach(adapter, sources, "a")
    engine.hold = threading.Event()
    serving = threading.Thread(target=score, args=(adapter, ["hello"], "a"))
    serving.start()
    assert engine.entered.wait(5)
    evicting = threading.Thread(target=adapter.unload_lora, args=("a",))
    evicting.start()
    try:
        assert wait_until(lambda: str(sources["a"]) in adapter._draining)
        with pytest.raises(LoraUnavailableError, match="already being evicted"):
            adapter.unload_lora("a")
        assert str(sources["a"]) in adapter._draining
    finally:
        engine.hold.set()
    serving.join(5)
    evicting.join(5)
    attach(adapter, sources, "a")

    assert not evicting.is_alive()
    assert adapter._draining == set()
    assert score(adapter, ["hello"], lora="a")


def test_unloading_the_model_forgets_its_slots(cuda_free, checkpoint, tmp_path):
    adapter, _, sources = loaded(checkpoint, tmp_path)
    attach(adapter, sources, "a")

    adapter.unload()

    assert adapter._lora_slots == {}
    assert adapter.memory_footprint() == 0
    with pytest.raises(RuntimeError):
        score(adapter, ["hello"])


class Graphs:
    def __init__(self, engine, tokens, limit, device):
        self.largest = max(tokens)

    def capture(self, rows):
        self.rows = rows

    def run(self, rows, adapters=None):
        return None


EAGER = {"allow_eager_rows": True}


@pytest.mark.parametrize(
    ("options", "longest"),
    [
        ({"max_seq_length": 512, "reuse_prefix": False}, 512),
        ({"max_seq_length": 512, "max_prompt_tokens": 257, "reuse_prefix": False}, 257),
        ({"max_seq_length": 512, "max_prompt_tokens": 300}, None),
    ],
)
def test_graphs_must_hold_the_longest_row_the_model_accepts(cuda_free, checkpoint, tmp_path, options, longest):
    with pytest.raises(ValueError, match="allow_eager_rows") as error:
        loaded(checkpoint, tmp_path, max_forward_tokens=2048, graph_tokens=[128, 256], **options)
    if longest is not None:
        assert f"can have {longest} " in str(error.value)


def test_a_device_without_graphs_needs_none_that_hold_the_longest_row(cuda_free, checkpoint):
    options = {"max_seq_length": 512, "max_forward_tokens": 512, "graph_tokens": [128], "reuse_prefix": False}
    adapter = QwenLabelTokenAdapter(
        str(checkpoint), prompt_template=TEMPLATE, labels=LABELS, none_label=" NONE", **options
    )

    adapter.load("cpu")

    (row,) = adapter.extract([Item(text="hello " * 300)], output_schema=SCHEMA).data
    assert set(row) == set(SCHEMA)
    with pytest.raises(ValueError, match="can have 512 "):
        adapter.load("cuda:0")


def test_the_shared_prefix_does_not_count_against_the_largest_graph(cuda_free, checkpoint, tmp_path):
    _, engine, _ = loaded(checkpoint, tmp_path)
    prefix = len(engine.prefix)
    assert prefix > 0

    adapter, _, _ = loaded(checkpoint, tmp_path, max_prompt_tokens=128 + prefix, graph_tokens=[128])
    assert adapter._graph_tokens == (128,)
    with pytest.raises(ValueError, match="can have 129 "):
        loaded(checkpoint, tmp_path, max_prompt_tokens=129 + prefix, graph_tokens=[128])


def test_the_first_eager_forward_of_a_model_with_graphs_is_logged_once(
    cuda_free, checkpoint, tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(fast, "PackedGraphs", Graphs)
    adapter, _, _ = loaded(checkpoint, tmp_path, graph_tokens=[512])
    score(adapter, ["before any graph is recorded"])
    assert "eagerly" not in caplog.text
    assert adapter.eager_forwards == 0

    adapter.warmup()
    score(adapter, ["one"])
    score(adapter, ["two"])
    assert caplog.text.count("eagerly") == 1
    assert adapter.eager_forwards == 2


def test_fp8_needs_a_gpu_that_has_it(cuda_free, checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 6))
    with pytest.raises(ValueError, match=r"compute capability 8\.9 .* has 8\.6"):
        loaded(checkpoint, tmp_path)

    adapter = QwenLabelTokenAdapter(str(checkpoint), prompt_template=TEMPLATE, labels=LABELS, none_label=" NONE")
    adapter.load("cuda:0")
    assert score(adapter, ["hello"])[0]["q0"]["type"] == "noul"


def test_warm_up_primes_a_row_longer_than_the_largest_graph(cuda_free, checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(fast, "PackedGraphs", Graphs)
    _, engine, _ = loaded(
        checkpoint,
        tmp_path,
        max_seq_length=512,
        max_forward_tokens=2048,
        graph_tokens=[128, 256],
        reuse_prefix=False,
        **EAGER,
    )

    assert engine.primed == 512


def test_graphs_are_recorded_by_the_warm_up_and_count_in_the_footprint(cuda_free, checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(fast, "PackedGraphs", Graphs)
    reserved = itertools.count(0, 100)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: next(reserved))
    adapter, _, _ = loaded(
        checkpoint,
        tmp_path,
        max_seq_length=512,
        max_forward_tokens=2048,
        graph_tokens=[128, 256],
        reuse_prefix=False,
        **EAGER,
    )
    assert adapter._graphs is None, "the loader keeps every recording off while load() runs"
    assert adapter.memory_footprint() == 100

    adapter.warmup()

    assert len(adapter._graphs.rows) == 512
    assert adapter.memory_footprint() == 200


def test_a_warm_up_without_graph_tokens_records_nothing(cuda_free, checkpoint, tmp_path):
    adapter, _, _ = loaded(checkpoint, tmp_path)
    adapter.warmup()
    assert adapter._graphs is None


def test_the_engine_refuses_adapters_it_cannot_reproduce(tmp_path):
    model = SimpleNamespace(lora_rank=8, layers=[])
    for config, match in [
        ({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "use_dora": True}, "use_dora"),
        ({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "modules_to_save": ["lm_head"]}, "modules_to_save"),
        ({"peft_type": "LORA", "r": 4, "lora_alpha": 16}, "rank 8"),
        ({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "bias": "all"}, "bias"),
        ({"peft_type": "IA3"}, "PEFT LoRA"),
        ({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "alora_invocation_tokens": [5]}, "alora_invocation_tokens"),
        ({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "alora_invocation_tokens": []}, "alora_invocation_tokens"),
    ]:
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match=match):
            fast.Model.read_lora(model, tmp_path)


def test_a_lora_tensor_must_have_the_shape_of_its_projection_member(tmp_path):
    linear = fast.Linear(torch.zeros(6, 4), "bf16")
    linear.lora_a = torch.zeros(1, 16, 4, dtype=torch.bfloat16)
    linear.lora_b = torch.zeros(1, 6, 16, dtype=torch.bfloat16)
    layer = {"gate_up": linear, "gate_up_keys": ["mlp.gate_proj", "mlp.up_proj"], "gate_up_sizes": [3, 3]}
    model = SimpleNamespace(lora_rank=8, layers=[layer])
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}))
    prefix = "base_model.model.model.layers.0.mlp.gate_proj."
    tensors = {prefix + "lora_A.weight": torch.zeros(8, 4), prefix + "lora_B.weight": torch.zeros(4, 8)}
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))

    with pytest.raises(ValueError, match=r"expected \(3, 8\)"):
        fast.Model.read_lora(model, tmp_path)


@pytest.mark.parametrize("half", ["lora_A", "lora_B"])
def test_a_lora_projection_needs_both_of_its_halves(tmp_path, half):
    linear = fast.Linear(torch.zeros(6, 4), "bf16")
    linear.lora_a = torch.zeros(1, 16, 4, dtype=torch.bfloat16)
    linear.lora_b = torch.zeros(1, 6, 16, dtype=torch.bfloat16)
    layer = {"gate_up": linear, "gate_up_keys": ["mlp.gate_proj", "mlp.up_proj"], "gate_up_sizes": [3, 3]}
    model = SimpleNamespace(lora_rank=8, layers=[layer])
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}))
    prefix = "base_model.model.model.layers.0.mlp."
    shapes = {"lora_A": (8, 4), "lora_B": (3, 8)}
    tensors = {f"{prefix}up_proj.{name}.weight": torch.zeros(shape) for name, shape in shapes.items()}
    tensors[f"{prefix}gate_proj.{half}.weight"] = torch.zeros(shapes[half])
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))

    with pytest.raises(ValueError, match=r"both lora_A and lora_B: layers\.0\.mlp\.gate_proj$"):
        fast.Model.read_lora(model, tmp_path)


@pytest.mark.parametrize(("half", "value"), [("lora_A", float("nan")), ("lora_B", float("inf")), ("lora_B", 3e38)])
def test_an_adapter_with_a_weight_that_is_not_finite_is_refused(tmp_path, half, value):
    """In bf16 every slot runs on every row, so it would spoil the rows of the other adapters. 3e38 overflows when
    alpha / r is folded in.
    """
    linear = fast.Linear(torch.zeros(3, 4), "bf16")
    linear.lora_a = torch.zeros(1, 16, 4, dtype=torch.bfloat16)
    linear.lora_b = torch.zeros(1, 3, 16, dtype=torch.bfloat16)
    layer = {"up": linear, "up_keys": ["mlp.up_proj"], "up_sizes": [3]}
    model = SimpleNamespace(lora_rank=8, layers=[layer], head=torch.zeros(1))
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}))
    prefix = "base_model.model.model.layers.0.mlp.up_proj."
    tensors = {prefix + "lora_A.weight": torch.ones(8, 4), prefix + "lora_B.weight": torch.ones(3, 8)}
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))
    fast.Model.read_lora(model, tmp_path)
    tensors[f"{prefix}{half}.weight"][1, 2] = value
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))

    with pytest.raises(ValueError, match=rf"up_proj\.{half}\.weight is not finite"):
        fast.Model.read_lora(model, tmp_path)


def test_a_product_that_overflows_in_one_bf16_slot_stays_in_the_rows_of_that_slot():
    linear = fast.Linear(torch.randn(3, 4, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16), "bf16")
    linear.lora_a = torch.zeros(2, 16, 4, dtype=torch.bfloat16)
    linear.lora_b = torch.ones(2, 3, 16, dtype=torch.bfloat16)
    linear.lora_a[0] = 0.5
    x, rows = torch.ones(3, 4, dtype=torch.bfloat16), torch.tensor([-1, 0, 1])
    before = linear(x, rows)
    linear.lora_a[1] = 3e38
    assert linear.lora_a.isfinite().all()

    after = linear(x, rows)

    assert torch.equal(after[:2], before[:2])
    assert not torch.equal(after[0], after[1])
    assert not after[2].isfinite().any()


@pytest.mark.parametrize(("device", "enabled"), [("cuda", 1), ("cpu", 0)])
def test_a_bf16_model_keeps_its_compiled_kernels_on_cuda(monkeypatch, device, enabled):
    """It has no FP8 product to tune, but its other Triton kernels also belong in the kernel cache."""
    cache = SimpleNamespace(enable=MagicMock(return_value=True))
    fp8 = SimpleNamespace(_matmul=SimpleNamespace(), m_bucket=lambda rows: rows)
    lora = SimpleNamespace(_matmul_lora=SimpleNamespace())
    for name, module in {"_kernel_cache": cache, "_fp8_triton": fp8, "_lora_triton": lora}.items():
        monkeypatch.setitem(sys.modules, f"sie_server.adapters.{name}", module)
        monkeypatch.setattr(sie_server.adapters, name, module, raising=False)
    engine = object.__new__(fast.Engine)
    head = SimpleNamespace(device=torch.device(device))
    engine.m = SimpleNamespace(head=head, layers=[{"up": fast.Linear(torch.zeros(3, 4), "bf16")}])
    engine.quant = False

    engine.prime(64)

    assert cache.enable.call_count == enabled


def backbone_tensors():
    """Random tensors of a one linear-attention, one full-attention Qwen3.5 text backbone, by backbone name."""
    generator = torch.Generator().manual_seed(0)
    shapes = {"embed_tokens.weight": (16, 4), "norm.weight": (4,)}
    linear = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]
    attention = ["q_proj", "k_proj", "v_proj", "o_proj"]
    for index, (block, projections) in enumerate([("linear_attn", linear), ("self_attn", attention)]):
        p = f"layers.{index}."
        for name in ["input_layernorm", "post_attention_layernorm"]:
            shapes[f"{p}{name}.weight"] = (4,)
        for name in [*(f"{block}.{projection}" for projection in projections), "mlp.gate_proj", "mlp.up_proj"]:
            shapes[f"{p}{name}.weight"] = (4, 4)
        shapes[f"{p}mlp.down_proj.weight"] = (4, 4)
    shapes.update({"layers.0.linear_attn.conv1d.weight": (4, 1, 4), "layers.0.linear_attn.norm.weight": (4,)})
    shapes.update({"layers.0.linear_attn.A_log": (1,), "layers.0.linear_attn.dt_bias": (1,)})
    shapes.update({"layers.1.self_attn.q_norm.weight": (4,), "layers.1.self_attn.k_norm.weight": (4,)})
    return {name: torch.randn(shape, generator=generator).to(torch.bfloat16) for name, shape in shapes.items()}


def save_backbone(directory, prefix, tensors):
    directory.mkdir()
    config = {
        "layer_types": ["linear_attention", "full_attention"],
        "num_hidden_layers": 2,
        "rms_norm_eps": 1e-6,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 1,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "rope_theta": 10000.0,
    }
    (directory / "config.json").write_text(json.dumps(config))
    state = {prefix + name: value for name, value in tensors.items()}
    state["model.visual.blocks.0.norm1.weight"] = torch.ones(4)
    save_file(state, str(directory / "model.safetensors"))


def test_the_backbone_loads_from_the_causal_lm_and_the_multimodal_layouts(tmp_path):
    tensors = backbone_tensors()
    save_backbone(tmp_path / "causal", "model.", tensors)
    save_backbone(tmp_path / "multimodal", "model.language_model.", tensors)

    causal = fast.Model(tmp_path / "causal", [1, 2], "cpu", "bf16")
    multimodal = fast.Model(tmp_path / "multimodal", [1, 2], "cpu", "bf16")

    for model in (causal, multimodal):
        assert torch.equal(model.embed, tensors["embed_tokens.weight"])
        assert torch.equal(model.head, tensors["embed_tokens.weight"][[1, 2]].float())
        assert torch.equal(model.layers[0]["conv"], tensors["layers.0.linear_attn.conv1d.weight"].squeeze(1))
        assert torch.equal(model.layers[1]["o_proj"].weight, tensors["layers.1.self_attn.o_proj.weight"])


def test_weights_are_read_from_disk_in_parts_before_they_are_copied_to_the_device(tmp_path, monkeypatch):
    tensors = backbone_tensors()
    save_backbone(tmp_path / "causal", "model.", tensors)
    limit = tensors["embed_tokens.weight"][:2].nbytes
    monkeypatch.setattr(fast, "_READ_BYTES", limit)
    mapped, copied = [], []

    class Handle:
        def __init__(self, handle):
            self.handle = handle

        def keys(self):
            return self.handle.keys()

        def get_tensor(self, key):
            tensor = self.handle.get_tensor(key)
            mapped.append(tensor)
            return tensor

    @contextlib.contextmanager
    def recorded_open(*args):
        with safe_open(*args) as handle:
            yield Handle(handle)

    class DeviceCopies(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.is_meta:
                copied.extend(arg for arg in args if isinstance(arg, torch.Tensor) and not arg.is_meta)
            return out

    monkeypatch.setattr(safetensors, "safe_open", recorded_open)
    with DeviceCopies():
        fast.Model(tmp_path / "causal", [1, 2], "meta", "bf16")

    files = {tensor.untyped_storage().data_ptr() for tensor in mapped}
    assert sum(tensor.nbytes for tensor in copied) == sum(tensor.nbytes for tensor in tensors.values())
    assert not any(tensor.untyped_storage().data_ptr() in files for tensor in copied)
    assert max(tensor.nbytes for tensor in copied) <= limit


def test_a_layer_is_built_before_the_next_layer_is_copied_to_the_device(tmp_path, monkeypatch):
    tensors = backbone_tensors()
    save_backbone(tmp_path / "causal", "model.", tensors)
    events = []
    copy, build = fast.to_device, fast.Linear.__init__

    def record_copy(tensor, device):
        events.append(next(name for name, value in tensors.items() if torch.equal(value, tensor)))
        return copy(tensor, device)

    def record_build(*args):
        build(*args)
        events.append("built")

    monkeypatch.setattr(fast, "to_device", record_copy)
    monkeypatch.setattr(fast.Linear, "__init__", record_build)

    model = fast.Model(tmp_path / "causal", [1, 2], "cpu", "bf16")

    assert set(events) == {*tensors, "built"}
    second = next(position for position, event in enumerate(events) if event.startswith("layers.1."))
    projections = sum(isinstance(value, fast.Linear) for value in model.layers[0].values())
    assert events[:second].count("built") == projections
    assert not any(event.startswith("layers.0.") for event in events[second:])


def test_a_graph_bucket_holds_a_one_token_row_behind_a_long_shared_prefix():
    bucket = fast.Bucket(128, 128 // 3 + 8, 64, torch.device("cpu"), prefix=20)

    assert bucket.fits([[0]])


@pytest.mark.parametrize("prefix", [16, 40, 157, 708])
def test_filler_rows_run_a_long_shared_prefix_at_most_about_once_per_token(prefix):
    bucket = fast.Bucket(2048, 2048 // 3 + 8, 1024, torch.device("cpu"), prefix=prefix)
    rows = [[0] * 100] * 3
    assert bucket.fits(rows)

    spare = 2048 - 300
    fillers = -(-spare // bucket.filler)

    assert fillers * prefix <= spare + prefix


def test_filler_rows_stay_within_the_longest_row_of_a_bucket():
    bucket = fast.Bucket(256, 256 // 3 + 8, 24, torch.device("cpu"), prefix=157)

    assert bucket.filler == 24
    assert bucket.fits([[0]])


@pytest.mark.parametrize("prefix", [0, 2, 15])
def test_filler_rows_fit_the_smallest_delta_rule_group_behind_a_short_prefix(prefix):
    assert fast.Bucket(256, 256 // 3 + 8, 64, torch.device("cpu"), prefix=prefix).filler + prefix == fast.GROUPS[0]


def test_softmax_margins_keep_their_precision_far_from_the_boundary():
    calibration = {"spam": {"scale": 0.1, "bias": -1.8}}
    config = qwen_label_token.LabelConfig(TEMPLATE, LABELS, " NONE", "softmax", calibration)
    logits = torch.tensor([[20.0, 0.0, 0.0], [0.5, 2.0, -1.0], [-3.0, 1.0, 40.0]])

    got = config.probabilities(logits).double()

    for row, probabilities in zip(logits.double(), got, strict=True):
        for index, (scale, bias) in enumerate([(0.1, -1.8), (1.0, 0.0)]):
            margin = row[index] - torch.logsumexp(torch.cat([row[:index], row[index + 1 :]]), 0)
            assert probabilities[index].item() == pytest.approx(torch.sigmoid(scale * margin + bias).item(), abs=1e-6)
    assert got[0, 0] > 0.5


@pytest.mark.parametrize("token", [-1, 10_000, True])
def test_a_label_given_as_a_token_id_must_name_a_tokenizer_token(cuda_free, checkpoint, tmp_path, token):
    adapter, _, _ = loaded(checkpoint, tmp_path)
    config = qwen_label_token.LabelConfig(TEMPLATE, {"spam": token}, " NONE", "softmax", None)

    with pytest.raises(ValueError, match="token"):
        config.token_ids(adapter._tokenizer)


def test_classification_labels_name_the_models_own_labels(cuda_free, checkpoint, tmp_path):
    adapter, _, _ = loaded(checkpoint, tmp_path, loras=())
    items = [Item(text="buy cheap watches now"), Item(text="hello")]

    labeled = adapter.extract(items, labels=["harassment", "spam"])
    typed = adapter.extract(items, output_schema=SCHEMA).data

    assert labeled.data is None
    for row, answers in zip(labeled.classifications, typed, strict=True):
        assert {c["label"]: c["score"] for c in row} == {
            "spam": answers["q0"]["noul"],
            "harassment": answers["q1"]["noul"],
        }
        assert [c["score"] for c in row] == sorted((c["score"] for c in row), reverse=True)
    for labels, options, match in [
        (["violence"], None, "Unknown question name"),
        (["spam"], {"hypothesis_template": "About {}."}, "hypothesis_template"),
    ]:
        with pytest.raises(InvalidInputError, match=match):
            adapter.extract(items, labels=labels, options=options)


def test_an_input_over_the_character_budget_fails_alone(cuda_free, checkpoint, tmp_path):
    adapter, engine, _ = loaded(checkpoint, tmp_path, loras=(), max_seq_length=64, reuse_prefix=False)
    items = [Item(text="hello " * 1000), Item(text="buy cheap watches now")]

    output = adapter.extract(items, output_schema=SCHEMA)

    assert output.errors[0].code == ErrorCode.INPUT_TOO_LONG.value
    assert output.errors[1] is None
    assert set(output.data[1]) == {"q0", "q1"}
    assert len(engine.calls) == 1
    assert adapter.extract_item_costs(items)[0] == qwen_label_token.MAX_ITEM_TOKENS * 4


def test_an_input_over_the_token_limit_is_refused_with_its_length_and_the_limit(cuda_free, checkpoint, tmp_path):
    adapter, engine, _ = loaded(checkpoint, tmp_path, loras=(), max_seq_length=64, reuse_prefix=False)
    items = [Item(text="hello " * 61), Item(text="hello " * 60)]

    output = adapter.extract(items, output_schema=SCHEMA)

    assert output.errors[0].code == ErrorCode.INPUT_TOO_LONG.value
    assert output.errors[0].message == (
        "The text and its prompt need 65 tokens; the model reads at most 64. No input was truncated"
    )
    assert output.errors[1] is None
    assert [len(row) for call, _ in engine.calls for row in call] == [64]


def test_the_token_cache_keeps_accepted_rows_within_its_byte_budget(cuda_free, checkpoint, tmp_path, monkeypatch):
    adapter, _, _ = loaded(checkpoint, tmp_path, loras=(), max_seq_length=16, reuse_prefix=False)
    adapter._ids.clear()
    adapter._ids_bytes = 0
    long, short = adapter._render("hello " * 20), adapter._render("hello")

    adapter._encode([long, short])

    assert list(adapter._ids) == [short]
    monkeypatch.setattr(
        qwen_label_token, "_ID_CACHE_BYTES", 3 * qwen_label_token._cached_bytes(short, adapter._ids[short])
    )
    prompts = [adapter._render(word) for word in ("buy", "cheap", "watches", "now", "fine")]
    for prompt in prompts:
        adapter._encode([prompt])

    assert adapter._ids_bytes == sum(qwen_label_token._cached_bytes(p, ids) for p, ids in adapter._ids.items())
    assert adapter._ids_bytes <= qwen_label_token._ID_CACHE_BYTES
    assert list(adapter._ids)[-1] == prompts[-1]


THREE_LABELS = {**LABELS, "violence": " VIOLENT"}
TEXTS = ["buy cheap watches now", "hello", "you are awful"]
ABSENT = object()


def with_head(adapter, source, active=ABSENT):
    """Give ``source`` label rows in the model's order and, unless absent, ``active`` as its active label tokens."""
    ids = list(adapter._label_ids)
    torch.save({"weight": torch.zeros(len(ids), HIDDEN)}, source / "head.pt")
    tokens = {"label_token_ids": ids, **({} if active is ABSENT else {"active_label_token_ids": active})}
    (source / "label_tokens.json").write_text(json.dumps(tokens))


def raw_logits(adapter, engine, texts, slot):
    """The recording engine's label logits for ``texts`` read with ``slot``, before any label is left out."""
    rows = [adapter._encode([adapter._render(text)])[0] for text in texts]
    return engine.run_exact(rows, [slot] * len(rows))


def expected(raw, active):
    """Each label token's probability in the softmax of ``raw`` over the ``active`` token positions, 0 outside it."""
    probabilities = torch.zeros(raw.shape, dtype=torch.float64)
    probabilities[:, active] = torch.softmax(raw[:, active].double(), -1)
    return probabilities


def test_left_out_label_tokens_score_zero_and_the_rest_share_the_softmax():
    with_none = qwen_label_token.LabelConfig(TEMPLATE, THREE_LABELS, " NONE", "softmax", None)
    without_none = qwen_label_token.LabelConfig(TEMPLATE, THREE_LABELS, None, "softmax", None)
    logits = torch.tensor([[2.0, -1.0, 0.5, 0.3], [-3.0, 4.0, 1.0, 0.0], [30.0, 29.0, -40.0, 5.0]])
    out = torch.tensor([False, True, False, False])

    got = with_none.probabilities(logits, out)
    alone = without_none.probabilities(logits[:, :3], out[:3])

    want = expected(logits, [0, 2, 3])
    assert got[:, 1].tolist() == [0.0, 0.0, 0.0]
    torch.testing.assert_close(got.double(), want[:, :3], rtol=0, atol=1e-6)
    torch.testing.assert_close(got.double().sum(-1) + want[:, 3], torch.ones(3, dtype=torch.float64))
    assert alone[:, 1].tolist() == [0.0, 0.0, 0.0]
    torch.testing.assert_close(alone.double().sum(-1), torch.ones(3, dtype=torch.float64))
    assert torch.equal(with_none.probabilities(logits.masked_fill(out, float("-inf"))), got)
    assert torch.equal(without_none.probabilities(logits[:, :3], torch.ones(3, dtype=torch.bool)), torch.zeros(3, 3))


def test_an_adapter_trained_on_some_labels_scores_only_those(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    spam, _, none = adapter._label_ids
    with_head(adapter, sources["a"], [spam, none])
    attach(adapter, sources, "a")
    slot = adapter._lora_slots[str(sources["a"])]

    answers = score(adapter, TEXTS, lora="a")
    base = score(adapter, TEXTS)

    raw = raw_logits(adapter, engine, TEXTS, slot)
    want = expected(raw, [0, 2])
    assert set(adapter._restricted) == {slot}
    for answer, probabilities in zip(answers, want, strict=True):
        assert answer["q1"]["noul"] == 0.0
        assert answer["q0"]["noul"] == pytest.approx(probabilities[0].item(), abs=1e-6)
        assert answer["q0"]["noul"] + probabilities[2].item() == pytest.approx(1.0, abs=1e-6)
    for answer, probabilities in zip(base, expected(raw_logits(adapter, engine, TEXTS, -1), [0, 1, 2]), strict=True):
        assert [answer["q0"]["noul"], answer["q1"]["noul"]] == pytest.approx(probabilities[:2].tolist(), abs=1e-6)


def test_a_mixed_batch_leaves_out_each_rows_untrained_labels_in_one_forward(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    spam, harassment, none = adapter._label_ids
    with_head(adapter, sources["a"], [spam, none])
    with_head(adapter, sources["b"], [harassment, none])
    with_head(adapter, sources["c"])
    attach(adapter, sources, "a", "b", "c")
    texts_by_lora = [("a", TEXTS[:2]), ("b", TEXTS[1:]), ("c", TEXTS), (None, TEXTS[:1])]
    solo = [adapter.extract(**group).data for group in _groups(texts_by_lora)]
    engine.calls.clear()

    groups = _groups(texts_by_lora)
    adapter.prime_extract_groups(groups)
    primed = [adapter.extract(**group).data for group in groups]

    assert len(engine.calls) == 1
    assert primed == solo
    active = {"a": [0, 2], "b": [1, 2]}
    for (lora, texts), answers in zip(texts_by_lora, primed, strict=True):
        slot = -1 if lora is None else adapter._lora_slots[str(sources[lora])]
        want = expected(raw_logits(adapter, engine, texts, slot), active.get(lora, [0, 1, 2]))
        for answer, probabilities in zip(answers, want, strict=True):
            assert [answer["q0"]["noul"], answer["q1"]["noul"]] == pytest.approx(probabilities[:2].tolist(), abs=1e-6)
    assert [answer["q1"]["noul"] for answer in primed[0]] == [0.0, 0.0]
    assert [answer["q0"]["noul"] for answer in primed[1]] == [0.0, 0.0]


def test_an_adapter_without_active_labels_scores_every_label_even_in_a_reused_slot(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path, max_loaded_loras=1)
    spam, _, none = adapter._label_ids
    with_head(adapter, sources["a"], [spam, none])
    with_head(adapter, sources["b"])
    attach(adapter, sources, "a")
    adapter.unload_lora("a")
    attach(adapter, sources, "b")

    answers = score(adapter, TEXTS, lora="b")

    assert adapter._lora_slots == {str(sources["b"]): 0}
    assert adapter._restricted == {}
    raw = raw_logits(adapter, engine, TEXTS, 0)
    assert torch.equal(adapter.label_logits(engine.calls[-1][0], [0] * len(TEXTS)), raw)
    today = adapter._config.probabilities(raw).tolist()
    assert [[answer["q0"]["noul"], answer["q1"]["noul"]] for answer in answers] == today
    adapter.unload_lora("b")
    attach(adapter, sources, "c")
    assert score(adapter, TEXTS, lora="c") == answers


def test_active_labels_must_be_distinct_label_tokens_with_none_labels(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    spam, harassment, none = adapter._label_ids
    for active in [
        None,
        "spam",
        {"spam": spam},
        [none],
        [spam, harassment],
        [spam, spam, none],
        [spam, 10_000],
        [True, none],
        [float(spam), none],
    ]:
        with_head(adapter, sources["a"], active)
        with pytest.raises(ValueError, match="active_label_token_ids must list distinct token ids"):
            attach(adapter, sources, "a")

    assert adapter._lora_slots == {}
    assert engine.m.placed == {}


def test_sigmoid_scoring_scores_an_adapters_untrained_labels_zero(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path, scoring="sigmoid")
    spam, _, none = adapter._label_ids
    with_head(adapter, sources["a"], [spam, none])
    with_head(adapter, sources["b"])
    attach(adapter, sources, "a", "b")

    for lora in ("a", "b"):
        raw = raw_logits(adapter, engine, TEXTS, adapter._lora_slots[str(sources[lora])])
        for answer, logits in zip(score(adapter, TEXTS, lora=lora), raw, strict=True):
            margins = torch.sigmoid(logits[:2] - logits[2]).tolist()
            assert answer["q0"]["noul"] == pytest.approx(margins[0], abs=1e-6)
            assert answer["q1"]["noul"] == (0.0 if lora == "a" else pytest.approx(margins[1], abs=1e-6))
    with pytest.raises(InvalidInputError, match="no exclusive choice"):
        adapter.extract([Item(text="hello")], labels=["spam", "harassment"], options={"multi_label": False})


def test_an_exclusive_classification_scores_the_requested_labels_against_each_other(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path, labels=THREE_LABELS)
    spam, _, violence, none = adapter._label_ids
    with_head(adapter, sources["a"], [spam, violence, none])
    attach(adapter, sources, "a")
    items = [Item(text=text) for text in TEXTS]
    requested = ["spam", "harassment"]

    for lora, slot, active in [(None, -1, [0, 1, 3]), ("a", adapter._lora_slots[str(sources["a"])], [0, 3])]:
        options = {"multi_label": False, **({} if lora is None else {"lora": lora})}
        exclusive = adapter.extract(items, labels=requested, options=options).classifications
        independent = adapter.extract(items, labels=requested, options={"lora": lora} if lora else None)
        single = adapter.extract(items, labels=["spam"], options=options).classifications

        raw = raw_logits(adapter, engine, TEXTS, slot)
        want = expected(raw, active)
        whole = expected(raw, [0, 1, 2, 3] if lora is None else [0, 2, 3])
        for row, alone, probabilities, every in zip(exclusive, single, want, whole, strict=True):
            scores = {c["label"]: c["score"] for c in row}
            assert scores == pytest.approx({"spam": probabilities[0].item(), "harassment": probabilities[1].item()})
            assert sum(scores.values()) + probabilities[3].item() == pytest.approx(1.0, abs=1e-6)
            assert alone == [{"label": "spam", "score": pytest.approx(every[0].item(), abs=1e-6)}]
        for row, every in zip(independent.classifications, whole, strict=True):
            assert {c["label"]: c["score"] for c in row} == pytest.approx(
                {"spam": every[0].item(), "harassment": every[1].item()}, abs=1e-6
            )
        if lora == "a":
            assert all(c["score"] == 0.0 for row in exclusive for c in row if c["label"] == "harassment")


def test_an_exclusive_choice_names_each_label_once_and_one_the_adapter_scores(cuda_free, checkpoint, tmp_path):
    labels = {**THREE_LABELS, "other": " NONE"}
    adapter, engine, sources = loaded(checkpoint, tmp_path, labels=labels, none_label=None)
    spam, harassment, _, _ = adapter._label_ids
    with_head(adapter, sources["a"], [spam, harassment])
    attach(adapter, sources, "a")
    items = [Item(text=text) for text in TEXTS]
    exclusive = {"multi_label": False, "lora": "a"}

    with pytest.raises(InvalidInputError, match="each label once"):
        adapter.extract(items, labels=["spam", "spam", "harassment"], options=exclusive)
    with pytest.raises(InvalidInputError, match="none of the requested labels"):
        adapter.extract(items, labels=["violence", "other"], options=exclusive)
    output = adapter.extract(items, labels=["spam", "violence"], options=exclusive)
    base = adapter.extract(items, labels=["violence", "other"], options={"multi_label": False})

    for row in output.classifications:
        assert row == [{"label": "spam", "score": 1.0}, {"label": "violence", "score": 0.0}]
    raw = raw_logits(adapter, engine, TEXTS, -1)
    for row, probabilities in zip(base.classifications, expected(raw, [2, 3]), strict=True):
        scores = {c["label"]: c["score"] for c in row}
        assert scores == pytest.approx({"violence": probabilities[2].item(), "other": probabilities[3].item()})
        assert sum(scores.values()) == pytest.approx(1.0, abs=1e-6)
    groups = _groups([("a", TEXTS)])
    groups[0].update(labels=["violence", "other"], output_schema=None, options=exclusive)
    adapter.prime_extract_groups([*groups, *_groups([(None, TEXTS)])])
    with pytest.raises(InvalidInputError, match="none of the requested labels"):
        adapter.extract(**groups[0])


def test_a_calibrated_exclusive_choice_is_rescaled_to_sum_to_one():
    two = qwen_label_token.LabelConfig(
        TEMPLATE, LABELS, None, "softmax", {"spam": {"bias": 1.0}, "harassment": {"bias": 1.0}}
    )
    three = qwen_label_token.LabelConfig(
        TEMPLATE, THREE_LABELS, " NONE", "softmax", {"spam": {"scale": 0.5}, "violence": {"scale": 2.0, "bias": -0.3}}
    )
    plain = qwen_label_token.LabelConfig(TEMPLATE, THREE_LABELS, " NONE", "softmax", None)
    logits = torch.tensor([[2.0, -1.0, 0.5, 0.3], [-3.0, 4.0, 1.0, 0.0], [30.0, 29.0, -40.0, 5.0]])
    every, out = torch.zeros(4, dtype=torch.bool), torch.tensor([False, True, False, False])

    tie = two.probabilities(torch.zeros(1, 2), every[:2])
    rescaled = three.probabilities(logits, every)
    left_out = three.probabilities(logits, out)

    assert tie.tolist() == [[0.5, 0.5]]
    far = qwen_label_token.LabelConfig(
        TEMPLATE, LABELS, None, "softmax", {"spam": {"bias": -1000.0}, "harassment": {"bias": -1000.0}}
    )
    assert far.probabilities(torch.zeros(1, 2), every[:2]).tolist() == [[0.5, 0.5]]
    assert two.probabilities(torch.zeros(1, 2))[0].tolist() == pytest.approx([0.7310586, 0.7310586])
    none = torch.softmax(logits.double(), -1)[:, 3]
    calibrated = three.probabilities(logits).double()
    total = calibrated.sum(-1) + none
    torch.testing.assert_close(rescaled.double(), calibrated / total[:, None])
    torch.testing.assert_close(rescaled.double().sum(-1) + none / total, torch.ones(3, dtype=torch.float64))
    assert left_out[:, 1].tolist() == [0.0, 0.0, 0.0]
    assert [sum(row) for row in (rescaled.double() > 0.5).tolist()] == [1, 1, 1]
    assert torch.equal(plain.probabilities(logits, out), plain.probabilities(logits.masked_fill(out, float("-inf"))))
    assert torch.equal(three.probabilities(logits), three.probabilities(logits.masked_fill(every, float("-inf"))))


def scoring_config(directory, version, **fields):
    config = {"format_id": "label-token-scoring-v1", "version": version, **fields}
    (directory / "decision_config.json").write_text(json.dumps(config))


def with_weights(directory):
    """The two files a LoRA source must ship; the recording engine reads neither."""
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (directory / name).touch()


@pytest.fixture
def versioned(checkpoint, tmp_path, cuda_free, monkeypatch):
    """A copy of the checkpoint for a scoring config of its own."""
    directory = tmp_path / "base"
    shutil.copytree(checkpoint, directory)
    monkeypatch.setattr(qwen_label_token, "resolve_checkpoint", lambda *args, **kwargs: directory)
    return directory


def in_segment(texts, *segments):
    return [
        Item(text=text, metadata=None if segment is None else {"segment": segment})
        for text, segment in zip(texts, segments, strict=True)
    ]


def ask(adapter, items, lora=None, names=tuple(THREE_LABELS)):
    schema = {name: {"type": "noul"} for name in names}
    return adapter.extract(items, output_schema=schema, options=None if lora is None else {"lora": lora})


def calibrated(p, scale, bias):
    return torch.sigmoid(scale * torch.logit(torch.tensor(p, dtype=torch.float64)) + bias).item()


def test_the_base_checkpoints_scoring_config_applies_to_rows_without_a_lora(versioned, tmp_path):
    scoring_config(
        versioned,
        "base-v1",
        calibration={"spam": {"scale": 0.5, "bias": -0.25}},
        segments={"chat": ["harassment", "spam"], "comment": list(THREE_LABELS)},
    )
    adapter, engine, _ = loaded(versioned, tmp_path, labels=THREE_LABELS)

    chat, comment = ask(adapter, in_segment(TEXTS[:2], "chat", "comment")).data

    raw = raw_logits(adapter, engine, TEXTS[:2], -1)
    assert chat["violence"] == {"type": "not_applicable", "version": "base-v1"}
    for answers, row in [(chat, raw[:1]), (comment, raw[1:])]:
        want = expected(row, [0, 1, 2, 3])[0].tolist()
        assert answers["spam"]["noul"] == pytest.approx(calibrated(want[0], 0.5, -0.25), abs=1e-6)
        assert answers["harassment"]["noul"] == pytest.approx(want[1], abs=1e-6)
        assert {answer["version"] for answer in answers.values()} == {"base-v1"}


def test_a_lora_without_a_scoring_config_inherits_nothing_from_the_base_checkpoints(versioned, checkpoint, tmp_path):
    plain, _, sources = loaded(checkpoint, tmp_path, labels=THREE_LABELS)
    attach(plain, sources, "a")
    items = [Item(text=text) for text in TEXTS]
    today = plain.extract(items, output_schema=SCHEMA, options={"lora": "a"})
    scoring_config(versioned, "base-v1", calibration={"spam": {"scale": 0.5}}, segments={"chat": ["spam"]})
    adapter, _, _ = loaded(versioned, tmp_path, labels=THREE_LABELS)
    attach(adapter, sources, "a")

    output = adapter.extract(items, output_schema=SCHEMA, options={"lora": "a"})

    assert output == today
    assert all(
        set(answer) == {"type", "noul", "answer", "confidence"} for row in output.data for answer in row.values()
    )
    refused = ask(adapter, in_segment(TEXTS[:1], "chat"), lora="a")
    assert refused.errors[0].message == "This model has no segments; omit segment"
    assert refused.data[0]["spam"]["param"] == "segment"
    assert "version" not in refused.data[0]["spam"]


def test_one_forward_scores_each_slot_with_its_own_version_calibration_and_segments(versioned, tmp_path):
    scoring_config(versioned, "base-v1", segments={"chat": ["spam", "violence"]})
    adapter, engine, sources = loaded(versioned, tmp_path, labels=THREE_LABELS)
    spam, harassment, _, none = adapter._label_ids
    scoring_config(sources["a"], "a-v1", calibration={"spam": {"scale": 2.0}}, segments={"chat": ["spam", "violence"]})
    with_head(adapter, sources["a"], [spam, harassment, none])
    scoring_config(
        sources["b"],
        "b-v7",
        calibration={"spam": {"scale": 0.5, "bias": 1.0}},
        segments={"mail": ["spam"], "chat": ["harassment", "spam"]},
    )
    attach(adapter, sources, "a", "b", "c")
    asked = [
        ("a", in_segment(TEXTS[:2], "chat", "chat")),
        ("b", in_segment(TEXTS, "chat", "mail", "chat")),
        ("c", in_segment(TEXTS[:1], None)),
        (None, in_segment(TEXTS[1:], "chat", "chat")),
    ]

    def groups():
        schema = {name: {"type": "noul"} for name in THREE_LABELS}
        return [
            {"items": list(items), "output_schema": schema, "options": None if lora is None else {"lora": lora}}
            for lora, items in asked
        ]

    solo = [adapter.extract(**group) for group in groups()]
    engine.calls.clear()
    batch = groups()
    adapter.prime_extract_groups(batch)
    primed = [adapter.extract(**group) for group in batch]

    assert len(engine.calls) == 1
    assert primed == solo
    versions = [{answer.get("version") for row in output.data for answer in row.values()} for output in primed]
    assert versions == [{"a-v1"}, {"b-v7"}, {None}, {"base-v1"}]
    from_a, from_b, from_c, from_base = (output.data for output in primed)
    slots = {name: adapter._lora_slots[str(sources[name])] for name in "abc"}
    for answers, raw in zip(from_a, raw_logits(adapter, engine, TEXTS[:2], slots["a"]), strict=True):
        # In the segment and not scored by the adapter: 0. Outside the segment: not applicable, still in the softmax.
        assert answers["spam"]["noul"] == pytest.approx(
            calibrated(expected(raw[None], [0, 1, 3])[0, 0].item(), 2.0, 0.0)
        )
        assert (answers["violence"]["noul"], answers["harassment"]["type"]) == (0.0, "not_applicable")
    for answers, raw, segment in zip(
        from_b, raw_logits(adapter, engine, TEXTS, slots["b"]), ("chat", "mail", "chat"), strict=True
    ):
        want = expected(raw[None], [0, 1, 2, 3])[0].tolist()
        assert answers["spam"]["noul"] == pytest.approx(calibrated(want[0], 0.5, 1.0), abs=1e-6)
        assert answers["violence"]["type"] == "not_applicable"
        assert (answers["harassment"].get("noul") is None) is (segment == "mail")
    want = expected(raw_logits(adapter, engine, TEXTS[:1], slots["c"]), [0, 1, 2, 3])[0].tolist()
    assert [from_c[0][name]["noul"] for name in THREE_LABELS] == pytest.approx(want[:3], abs=1e-6)
    for answers, raw in zip(from_base, raw_logits(adapter, engine, TEXTS[1:], -1), strict=True):
        want = expected(raw[None], [0, 1, 2, 3])[0].tolist()
        assert [answers["spam"]["noul"], answers["violence"]["noul"]] == pytest.approx([want[0], want[2]], abs=1e-6)
        assert answers["harassment"] == {"type": "not_applicable", "version": "base-v1"}


def test_one_forward_scores_each_slot_in_its_own_scoring_mode(versioned, tmp_path):
    scoring_config(versioned, "base-v1", scoring="sigmoid")
    adapter, engine, sources = loaded(versioned, tmp_path, labels=THREE_LABELS)
    scoring_config(sources["a"], "a-v1", scoring="sigmoid", calibration={"spam": {"scale": 2.0, "bias": -0.5}})
    scoring_config(sources["b"], "b-v1", scoring="softmax")
    attach(adapter, sources, "a", "b", "c")
    asked = [("a", TEXTS), ("b", TEXTS), ("c", TEXTS[:2]), (None, TEXTS)]

    def groups():
        schema = {name: {"type": "noul"} for name in THREE_LABELS}
        return [
            {
                "items": [Item(text=text) for text in texts],
                "output_schema": schema,
                "options": None if lora is None else {"lora": lora},
            }
            for lora, texts in asked
        ]

    solo = [adapter.extract(**group) for group in groups()]
    engine.calls.clear()
    batch = groups()
    adapter.prime_extract_groups(batch)
    primed = [adapter.extract(**group) for group in batch]

    assert len(engine.calls) == 1
    assert primed == solo
    for (lora, texts), output in zip(asked, primed, strict=True):
        raw = raw_logits(adapter, engine, texts, -1 if lora is None else adapter._lora_slots[str(sources[lora])])
        margins = raw[:, :3].double() - raw[:, 3:].double()
        if lora == "a":
            margins[:, 0] = 2.0 * margins[:, 0] - 0.5
        # c has no file: the profile's softmax applies, not the base checkpoint file's sigmoid.
        want = torch.sigmoid(margins) if lora in ("a", None) else expected(raw, [0, 1, 2, 3])[:, :3]
        got = [[answers[name]["noul"] for name in THREE_LABELS] for answers in output.data]
        torch.testing.assert_close(torch.tensor(got, dtype=torch.float64), want, atol=1e-6, rtol=0)


def test_an_exclusive_choice_follows_the_scoring_mode_of_the_selected_adapter(cuda_free, checkpoint, tmp_path):
    adapter, _, sources = loaded(checkpoint, tmp_path, labels=THREE_LABELS)
    scoring_config(sources["a"], "a-v1", scoring="sigmoid")
    attach(adapter, sources, "a", "b")
    choice = {"labels": ["spam", "violence"]}

    with pytest.raises(InvalidInputError, match="no exclusive choice"):
        adapter.extract([Item(text="hello")], **choice, options={"multi_label": False, "lora": "a"})
    for lora in ("b", None):
        output = adapter.extract([Item(text="hello")], **choice, options={"multi_label": False, "lora": lora})
        assert len(output.classifications[0]) == 2


def test_sigmoid_scoring_in_a_file_needs_the_models_none_label(cuda_free, checkpoint, tmp_path):
    adapter, _, sources = loaded(checkpoint, tmp_path, labels=THREE_LABELS, none_label=None)
    scoring_config(sources["a"], "a-v1", scoring="sigmoid")
    with pytest.raises(ValueError, match="none_label, which is required"):
        attach(adapter, sources, "a")


def test_a_config_without_calibration_keeps_the_profiles_or_raw_probabilities(cuda_free, checkpoint, tmp_path):
    raw, _, sources = loaded(checkpoint, tmp_path)
    scoring_config(sources["a"], "a-v1")
    attach(raw, sources, "a")
    profile, _, _ = loaded(checkpoint, tmp_path, calibration={"spam": {"scale": 2.0, "bias": 0.5}})
    attach(profile, sources, "a")

    for adapter in (raw, profile):
        with_file = score(adapter, TEXTS[:1], lora="a")[0]
        slot = adapter._lora_slots[str(sources["a"])]
        p = expected(raw_logits(adapter, adapter._engine, TEXTS[:1], slot), [0, 1, 2])[0, 0].item()
        assert with_file["q0"]["noul"] == pytest.approx(p if adapter is raw else calibrated(p, 2.0, 0.5), abs=1e-6)
        assert with_file["q0"]["version"] == "a-v1"


def test_labels_given_as_token_ids_need_no_scoring_config(cuda_free, checkpoint, tmp_path):
    by_text, _, sources = loaded(checkpoint, tmp_path)
    ids = by_text._label_ids
    by_id, _, _ = loaded(checkpoint, tmp_path, labels={"c0": ids[0], "c1": ids[1]}, none_label=ids[2])
    for adapter in (by_text, by_id):
        with_head(adapter, sources["a"])
        attach(adapter, sources, "a")
    schema = {"q0": {"type": "noul", "name": "c0"}, "q1": {"type": "noul", "name": "c1"}}
    items = [Item(text=text) for text in TEXTS]

    for options in (None, {"lora": "a"}):
        named = by_text.extract(items, output_schema=SCHEMA, options=options)
        assert by_id.extract(items, output_schema=schema, options=options) == named
        assert "version" not in named.data[0]["q0"]


def test_a_refused_input_keeps_its_place_and_answers_with_the_version_of_its_slot(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path, max_seq_length=64, reuse_prefix=False)
    scoring_config(sources["a"], "a-v1", segments={"chat": ["spam"], "mail": ["spam", "harassment"]})
    attach(adapter, sources, "a")
    items = [
        Item(text="hello", metadata={"segment": "chat"}),
        Item(text="hello"),
        Item(text="hello", metadata={"segment": "sms"}),
        Item(text="hello " * 80, metadata={"segment": "chat"}),
        Item(text="bad \ud800", metadata={"segment": "chat"}),
        Item(text="fine", metadata={"segment": "mail"}),
    ]

    output = ask(adapter, items, lora="a", names=("spam", "harassment"))

    assert [error and error.code for error in output.errors] == [
        None,
        "INVALID_INPUT",
        "INVALID_INPUT",
        "INPUT_TOO_LONG",
        "INVALID_INPUT",
        None,
    ]
    answers = [row["harassment"] for row in output.data]
    assert [answer["type"] for answer in answers] == ["not_applicable", *["input_error"] * 4, "noul"]
    assert {answer["version"] for answer in answers} == {"a-v1"}
    assert [answer.get("param") for answer in answers[1:5]] == ["segment", "segment", None, None]
    assert answers[1]["message"] == "This model needs a segment, one of ['chat', 'mail']"
    assert len(engine.calls[-1][0]) == 2
    assert adapter.extract(items, labels=["spam"], options={"lora": "a"}).classifications[1:5] == [[]] * 4


def test_text_the_tokenizer_cannot_encode_fails_alone_without_a_scoring_config(cuda_free, checkpoint, tmp_path):
    adapter, _, _ = loaded(checkpoint, tmp_path, loras=())
    items = [Item(text="bad \ud800"), Item(text="hello")]

    costs = adapter.extract_item_costs(items)
    output = adapter.extract(items, output_schema=SCHEMA)

    assert costs[0] == qwen_label_token.MAX_ITEM_TOKENS * 4
    assert [error and error.code for error in output.errors] == ["INVALID_INPUT", None]
    assert output.data == [{}, score(adapter, ["hello"])[0]]
    cut, _, _ = loaded(checkpoint, tmp_path, loras=(), max_prompt_tokens=6)
    beyond = "x" * (6 * qwen_label_token._CHARS_PER_TOKEN_BOUND) + "\ud800"
    errors = cut.extract([Item(text=beyond), Item(text=beyond[:-1])], output_schema=SCHEMA).errors
    assert [error and error.code for error in errors] == ["INVALID_INPUT", None]


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"format_id": "d3-code-readout-v1"}, "format_id"),
        ({"version": ""}, "version id"),
        ({"threshold": 0.5}, "accepts only"),
        ({"scoring": "argmax"}, "softmax or sigmoid"),
        ({"scoring": None}, "softmax or sigmoid"),
        ({"segments": {"chat": ["fraud"]}}, "segment 'chat'"),
        ({"segments": {"chat": [["spam"]]}}, "segment 'chat'"),
        ({"calibration": {"fraud": {"scale": 1.0}}}, "calibration"),
        ({"calibration": {"spam": {"scale": 1e6}}}, "needs a scale in"),
        ({"segments": {"chat": ["harassment"]}}, "must keep at least 1"),
    ],
)
def test_a_broken_scoring_config_refuses_its_slot_and_leaves_the_others(cuda_free, checkpoint, tmp_path, fields, match):
    adapter, engine, sources = loaded(checkpoint, tmp_path)
    spam, _, none = adapter._label_ids
    scoring_config(sources["a"], "a-v1")
    attach(adapter, sources, "a")
    before = score(adapter, TEXTS, lora="a"), score(adapter, TEXTS)
    with_head(adapter, sources["b"], [spam, none])
    scoring_config(sources["b"], **{"version": "b-v1", **fields})

    with pytest.raises(ValueError, match=match):
        attach(adapter, sources, "b")
    with_weights(sources["b"])
    with pytest.raises(ValueError, match=match):
        adapter.fetch_lora("b")

    assert engine.m.placed == {0: "a"}
    assert set(adapter._slot_scoring) == {0}
    assert (score(adapter, TEXTS, lora="a"), score(adapter, TEXTS)) == before


def test_a_broken_base_scoring_config_fails_the_load(versioned, tmp_path):
    scoring_config(versioned, "v1", segments={"chat": ["fraud"]})
    with pytest.raises(ValueError, match="segment 'chat'"):
        loaded(versioned, tmp_path)


def test_the_base_scoring_config_is_fetched_with_the_checkpoint_and_read_at_every_load(
    versioned, tmp_path, monkeypatch
):
    patterns = []

    def resolve(*args, allow_patterns, **kwargs):
        patterns.append(allow_patterns)
        return versioned

    monkeypatch.setattr(qwen_label_token, "resolve_checkpoint", resolve)
    scoring_config(versioned, "v1", segments={"chat": ["spam"]})
    adapter, _, _ = loaded(versioned, tmp_path, loras=())
    assert "decision_config.json" in patterns[0]
    assert ask(adapter, in_segment(["hello"], "chat"), names=("spam",)).data[0]["spam"]["version"] == "v1"

    adapter.unload()
    (versioned / "decision_config.json").unlink()
    adapter.load("cuda:0")

    assert set(score(adapter, ["hello"])[0]["q0"]) == {"type", "noul", "answer", "confidence"}


def test_calibration_lives_in_the_profile_or_with_the_weights(versioned, tmp_path):
    adapter, _, sources = loaded(versioned, tmp_path, calibration={"spam": {"scale": 2.0}})
    scoring_config(sources["a"], "a-v1", calibration={"spam": {"scale": 0.5}})
    with pytest.raises(ValueError, match="not both"):
        attach(adapter, sources, "a")
    scoring_config(versioned, "v1", calibration={"spam": {"scale": 0.5}})
    with pytest.raises(ValueError, match="not both"):
        loaded(versioned, tmp_path, calibration={"spam": {"scale": 2.0}})


def test_a_reused_slot_scores_with_the_config_of_the_adapter_it_holds(cuda_free, checkpoint, tmp_path):
    adapter, _, sources = loaded(checkpoint, tmp_path, max_loaded_loras=1)
    attach(adapter, sources, "c")
    plain = score(adapter, TEXTS, lora="c")
    adapter.unload_lora("c")
    scoring_config(sources["a"], "a-v1", calibration={"spam": {"scale": 0.5}}, segments={"chat": ["spam"]})
    scoring_config(sources["b"], "b-v1")
    attach(adapter, sources, "a")
    assert ask(adapter, in_segment(["hello"], "chat"), lora="a", names=("spam",)).data[0]["spam"]["version"] == "a-v1"

    adapter.unload_lora("a")
    attach(adapter, sources, "b")
    second = score(adapter, TEXTS, lora="b")
    adapter.unload_lora("b")
    attach(adapter, sources, "c")

    assert [{**answer, "version": "b-v1"} for row in plain for answer in row.values()] == [
        answer for row in second for answer in row.values()
    ]
    assert score(adapter, TEXTS, lora="c") == plain


def test_a_call_in_flight_keeps_the_scoring_of_the_slot_it_leased(cuda_free, checkpoint, tmp_path):
    adapter, engine, sources = loaded(checkpoint, tmp_path, max_loaded_loras=1)
    scoring_config(sources["a"], "a-v1")
    scoring_config(sources["b"], "b-v1")
    attach(adapter, sources, "a")
    engine.hold = threading.Event()
    answered = []
    serving = threading.Thread(target=lambda: answered.append(score(adapter, ["hello"], lora="a")))
    serving.start()
    assert engine.entered.wait(5)

    def swap():
        adapter.unload_lora("a")
        attach(adapter, sources, "b")

    swapping = threading.Thread(target=swap)
    swapping.start()
    try:
        assert wait_until(lambda: str(sources["a"]) in adapter._draining)
    finally:
        engine.hold.set()
    serving.join(5)
    swapping.join(5)

    assert answered[0][0]["q0"]["version"] == "a-v1"
    assert score(adapter, ["hello"], lora="b")[0]["q0"]["version"] == "b-v1"


@pytest.mark.parametrize("calibration", [{}, {"spam": {"scale": 0.5, "bias": 0.3}}])
def test_an_exclusive_choice_is_made_among_the_labels_of_the_segment_the_adapter_scores(
    cuda_free, checkpoint, tmp_path, calibration
):
    labels = {**THREE_LABELS, "other": " NONE", "fine": " fine"}
    adapter, engine, sources = loaded(checkpoint, tmp_path, labels=labels, none_label=None)
    spam, harassment, violence, _, _ = adapter._label_ids
    with_head(adapter, sources["a"], [spam, harassment, violence])
    segments = {
        "chat": ["spam", "harassment", "other"],
        "mail": ["spam", "violence"],
        "ads": ["other", "violence", "harassment"],
    }
    scoring_config(sources["a"], "a-v1", calibration=calibration, segments=segments)
    attach(adapter, sources, "a")
    options = {"multi_label": False, "lora": "a"}

    def choose(requested, *names):
        output = adapter.extract(in_segment(TEXTS[: len(names)], *names), labels=requested, options=options)
        rows = [{entry["label"]: entry["score"] for entry in row} for row in output.classifications]
        return rows, [error and error.message for error in output.errors]

    (chat, mail, ads), errors = choose(["spam", "harassment"], "chat", "mail", "ads")
    assert errors == [None] * 3
    assert sum(chat.values()) == pytest.approx(1.0, abs=1e-6)
    assert set(chat) == {"spam", "harassment"}
    if not calibration:
        want = expected(raw_logits(adapter, engine, TEXTS[:1], 0), [0, 1])[0].tolist()
        assert [chat["spam"], chat["harassment"]] == pytest.approx(want[:2], abs=1e-6)
    assert (mail, ads) == ({"spam": 1.0}, {"harassment": 1.0})
    # "other" applies in chat but the adapter does not score it; in mail neither label applies.
    (chat, mail, ads), errors = choose(["other", "harassment"], "chat", "mail", "ads")
    assert (chat, mail, ads) == ({"harassment": 1.0, "other": 0.0}, {}, {"harassment": 1.0, "other": 0.0})
    assert errors == [None] * 3
    (chat, mail, ads), errors = choose(["other", "violence"], "chat", "mail", "ads")
    assert (chat, mail, ads) == ({}, {"violence": 1.0}, {"violence": 1.0, "other": 0.0})
    assert errors == ["This adapter scores none of the requested labels", None, None]
    # The adapter scores neither label: still each input's own answer, by what applies to it.
    rows, errors = choose(["other", "fine"], "chat", "mail", "ads")
    assert rows == [{}, {}, {}]
    unscored = "This adapter scores none of the requested labels"
    assert errors == [unscored, None, unscored]


def test_an_exclusive_choice_with_none_label_scores_zero_where_the_segment_leaves_nothing(
    cuda_free, checkpoint, tmp_path
):
    adapter, _, sources = loaded(checkpoint, tmp_path, labels=THREE_LABELS)
    spam, harassment, _, none = adapter._label_ids
    with_head(adapter, sources["a"], [spam, harassment, none])
    for version, calibration in [("a-v1", {}), ("a-v2", {"spam": {"scale": 0.5}})]:
        scoring_config(
            sources["a"], version, calibration=calibration, segments={"chat": ["spam", "violence"], "mail": ["spam"]}
        )
        attach(adapter, sources, "a")
        output = adapter.extract(
            in_segment(TEXTS[:2], "chat", "mail"),
            labels=["harassment", "violence"],
            options={"multi_label": False, "lora": "a"},
        )
        assert output.classifications == [[{"label": "violence", "score": 0.0}], []]
        assert output.errors == [None, None]
        adapter.unload_lora("a")


@pytest.mark.asyncio
async def test_a_refused_load_does_not_evict_the_adapter_it_would_replace(cuda_free, checkpoint, tmp_path):
    adapter, _, sources = loaded(checkpoint, tmp_path, max_loaded_loras=1)
    scoring_config(sources["a"], "a-v1")
    scoring_config(sources["b"], "b-v1", segments={"chat": ["fraud"]})
    with_weights(sources["b"])
    attach(adapter, sources, "a")
    config = MagicMock()
    config.lora_revisions.return_value = {str(path): None for path in sources.values()}
    model = LoadedModel(config, adapter, "cpu", max_loras=1, lora_runtime=adapter.lora_runtime_config())
    model.loras[str(sources["a"])] = LoadedLora(str(sources["a"]))
    registry = ModelRegistry()
    registry._configs["policy"], registry._loaded["policy"] = config, model

    assert await registry.ensure_lora_loaded_async("policy", "b") == (False, True)
    await asyncio.wait_for(asyncio.gather(*registry._background_tasks), 5)

    assert registry.lora_load_failed("policy", "b")
    assert score(adapter, ["hello"], lora="a")[0]["q0"]["version"] == "a-v1"


def load_through_the_loader(sources, *, max_loras=10, **loadtime):
    """The model as a worker loads it from its config: the adapter's options, its load, then its LoRA residency."""
    config = ModelConfig.model_validate(
        {
            "sie_id": "acme/policy",
            "hf_id": "acme/policy",
            "tasks": {"extract": {}},
            "profiles": {
                "default": {
                    "max_batch_tokens": 8192,
                    "adapter_path": "sie_server.adapters.decision.qwen_label_token:QwenLabelTokenAdapter",
                    "adapter_options": {
                        "loadtime": {
                            "prompt_template": TEMPLATE,
                            "labels": LABELS,
                            "none_label": " NONE",
                            "linear": "fp8_triton",
                            "lora_paths": {name: str(path) for name, path in sources.items()},
                            **loadtime,
                        }
                    },
                }
            },
        }
    )
    registry = ModelRegistry(engine_config=EngineConfig(max_loras_per_model=max_loras))
    loader = registry._loader
    adapter = loader.instantiate_adapter("acme/policy", config, Path(), "cuda:0")
    loaded_model = loader.load_and_register("acme/policy", "cuda:0", adapter, config)
    registry._configs["acme/policy"], registry._loaded["acme/policy"] = config, loaded_model
    return registry, adapter


@pytest.fixture
def lora_sources(tmp_path):
    sources = {name: tmp_path / name for name in ("a", "b", "c")}
    for path in sources.values():
        path.mkdir()
        with_weights(path)
    return sources


@pytest.mark.asyncio
async def test_preloaded_adapters_serve_from_the_moment_the_model_is_loaded(cuda_free, lora_sources):
    registry, adapter = load_through_the_loader(lora_sources, preload_loras=["a", "b"])

    assert registry.loaded_lora_names("acme/policy") == ["a", "b"]
    for name in ("a", "b"):
        assert await registry.ensure_lora_loaded_async("acme/policy", name) == (True, False)
        assert score(adapter, ["hello"], lora=name)[0]["q0"]["type"] == "noul"
    with pytest.raises(LoraUnavailableError):
        score(adapter, ["hello"], lora="c")


@pytest.mark.asyncio
async def test_a_preloaded_adapter_is_not_evicted_for_another(cuda_free, lora_sources):
    registry, _ = load_through_the_loader(lora_sources, preload_loras=["a"], max_loras=2)

    for name in ("b", "c"):
        assert await registry.ensure_lora_loaded_async("acme/policy", name) == (False, True)
        await asyncio.wait_for(asyncio.gather(*registry._background_tasks), 5)

    assert registry.loaded_lora_names("acme/policy") == ["a", "c"]


def test_without_preload_loras_an_adapter_may_be_declared_before_its_weights_exist(cuda_free, lora_sources):
    shutil.rmtree(lora_sources["c"])

    registry, adapter = load_through_the_loader(lora_sources)

    assert registry.loaded_lora_names("acme/policy") == []
    assert adapter._engine.m.placed == {}


def test_a_preload_that_cannot_be_fetched_fails_the_load_before_the_base_weights_are_read(
    cuda_free, lora_sources, monkeypatch
):
    (lora_sources["b"] / "adapter_model.safetensors").unlink()
    read = MagicMock(side_effect=Model)
    monkeypatch.setattr(fast, "Model", read)

    with pytest.raises(ValueError, match="ships no adapter_model"):
        load_through_the_loader(lora_sources, preload_loras=["a", "b"])

    read.assert_not_called()


def test_a_preload_that_cannot_be_attached_fails_the_load(cuda_free, lora_sources, monkeypatch):
    monkeypatch.setattr(Model, "read_lora", MagicMock(side_effect=ValueError("LoRA slots take rank 8 adapters")))

    with pytest.raises(ValueError, match="rank 8"):
        load_through_the_loader(lora_sources, preload_loras=["a"])


def test_the_engines_lora_limit_bounds_the_preloads(cuda_free, lora_sources):
    with pytest.raises(ValueError, match="SIE_MAX_LORAS_PER_MODEL"):
        load_through_the_loader(lora_sources, preload_loras=["a", "b", "c"], max_loras=2)


@pytest.mark.parametrize(("declared", "slots"), [(None, 4), (2, 2), (4, 4)])
def test_a_profile_may_keep_fewer_adapters_than_the_engines_limit(cuda_free, lora_sources, declared, slots):
    options = {} if declared is None else {"max_loaded_loras": declared}
    registry, adapter = load_through_the_loader(lora_sources, max_loras=4, **options)

    assert adapter._max_loaded_loras == slots
    assert registry._loaded["acme/policy"].max_loras == slots


def test_a_profile_that_declares_more_adapters_than_the_engines_limit_does_not_load(cuda_free, lora_sources):
    with pytest.raises(ValueError, match=r"max_loaded_loras 64.*at most 10.*SIE_MAX_LORAS_PER_MODEL"):
        load_through_the_loader(lora_sources, max_loras=10, max_loaded_loras=64)


@contextlib.asynccontextmanager
async def served(adapter, sources, monkeypatch, config=None):
    """The adapter behind its worker, as ``/v1/decisions`` and the queue executor reach it."""
    config = config or ModelConfig.model_validate(
        {
            "sie_id": "acme/policy",
            "hf_id": "acme/policy",
            "tasks": {"extract": {}},
            "profiles": {
                "default": {
                    "max_batch_tokens": 8192,
                    "adapter_path": "sie_server.adapters.decision.qwen_label_token:QwenLabelTokenAdapter",
                    "adapter_options": {
                        "loadtime": {
                            "labels": THREE_LABELS,
                            "lora_paths": {name: str(path) for name, path in sources.items()},
                        }
                    },
                }
            },
        }
    )
    worker = ModelWorker(adapter, WorkerConfig(), model_name="acme/policy")
    registry = MagicMock(spec=ModelRegistry)
    registry.has_model.return_value = True
    registry.get_config.return_value = config
    registry.get.return_value = adapter
    registry.start_worker = AsyncMock(return_value=worker)
    route = SimpleNamespace(key="acme/policy", headers=dict)
    monkeypatch.setattr(systemone, "route_request", AsyncMock(return_value=route))
    app = FastAPI()
    app.include_router(decisions.router)
    app.state.registry = registry
    await worker.start()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            yield SimpleNamespace(client=client, executor=QueueExecutor(registry))
    finally:
        await worker.stop()


@pytest.mark.asyncio
async def test_decisions_answer_with_the_version_and_segments_of_the_selected_lora(versioned, tmp_path, monkeypatch):
    scoring_config(versioned, "base-v1", segments={"chat": ["spam"]})
    adapter, _, sources = loaded(versioned, tmp_path, labels=THREE_LABELS)
    scoring_config(sources["a"], "a-v1", segments={"chat": ["spam", "violence"], "mail": ["harassment"]})
    attach(adapter, sources, "a", "b")

    async with served(adapter, sources, monkeypatch) as server:

        async def post(**body):
            return await server.client.post("/v1/decisions", json={"model": "acme/policy", **body})

        base = (await post(input="hello", segment="chat")).json()
        selected = (await post(input="hello", segment="chat", lora_adapter="a")).json()
        plain = (await post(input="hello", lora_adapter="b")).json()
        batch = await post(
            inputs=[{"input": "hello", "segment": "mail"}, {"input": "fine"}, {"input": "x", "segment": "chat"}],
            questions=[{"type": "predicate", "name": "harassment"}],
            lora_adapter="a",
        )
        unsegmented = await post(input="hello", segment="chat", lora_adapter="b")
        missing = await post(input="hello", lora_adapter="a")

    assert (base["version"], [answer["name"] for answer in base["answers"]]) == ("base-v1", ["spam"])
    assert (selected["version"], [answer["name"] for answer in selected["answers"]]) == ("a-v1", ["spam", "violence"])
    assert "version" not in plain
    assert [answer["name"] for answer in plain["answers"]] == list(THREE_LABELS)
    assert batch.status_code == 200
    assert batch.json()["version"] == "a-v1"
    first, second, third = batch.json()["results"]
    assert first["answers"][0]["type"] == "predicate"
    assert second == {
        "error": {"code": "INVALID_INPUT", "message": "This model needs a segment, one of ['chat', 'mail']"}
    }
    assert third["answers"] == [{"type": "not_applicable", "name": "harassment"}]
    for response, message in [
        (unsegmented, "This model has no segments; omit segment"),
        (missing, "This model needs a segment, one of ['chat', 'mail']"),
    ]:
        assert response.status_code == 400
        error = response.json()["error"]
        assert (error["param"], error["code"], error["message"]) == ("segment", "INVALID_INPUT", message)


@pytest.mark.asyncio
async def test_queued_items_carry_the_version_of_their_slot_into_the_conflict_check(versioned, tmp_path, monkeypatch):
    """What the gateway receives: one work item per input, whichever worker and slot answered it."""
    adapter, engine, sources = loaded(versioned, tmp_path, labels=THREE_LABELS)
    scoring_config(sources["a"], "a-v1")
    scoring_config(sources["b"], "b-v1")
    attach(adapter, sources, "a", "b")
    request = decisions.normalize_fixed_request(
        {"model": "acme/policy", "inputs": [{"input": "hello"}, {"input": "fine"}]}, tuple(THREE_LABELS)
    )

    async def results(server, *loras):
        items = [
            ExtractBatchItem(
                work_item_id=str(index),
                request_id="r",
                item_index=index,
                total_items=len(loras),
                timestamp=time.time(),
                item=item,
                output_schema=request.output_schema,
                options={"overflow_policy": "error", "lora": lora},
            )
            for index, (item, lora) in enumerate(zip(request.items, loras, strict=True))
        ]
        batch = await server.executor.process_extract_batch(
            ProcessExtractBatchRequest(model_id="acme/policy", items=items)
        )
        return [msgpack.unpackb(outcome.result_msgpack, raw=False) for outcome in batch.outcomes]

    async with served(adapter, sources, monkeypatch) as server:
        one = await results(server, "a", "a")
        engine.calls.clear()
        two = await results(server, "a", "b")
        mixed = await results(server, "a", None)

    assert decisions.response_from_extract(one, request, 0)["version"] == "a-v1"
    assert len(engine.calls) == 2
    for answered in (two, mixed):
        with pytest.raises(decisions.ItemFailedError) as conflict:
            decisions.response_from_extract(answered, request, 0)
        assert conflict.value.code == decisions.VERSION_CONFLICT


@pytest.mark.asyncio
async def test_the_shipped_policy_vector_answers_every_policy_with_its_preloaded_adapter(
    cuda_free, checkpoint, tmp_path, monkeypatch
):
    """The catalog entry through its own load: requests name no adapter and get the adapter's version and calibration."""
    name = "superlinked/policy-vector-v3"
    config = ModelConfig.model_validate(yaml.safe_load((MODELS / f"{name.replace('/', '__')}.yaml").read_text()))
    loadtime = config.resolve_profile("default").loadtime
    letters = tmp_path / "checkpoint"
    shutil.copytree(checkpoint, letters)
    vocab = ["[UNK]", *WORDS, *(token.strip() for token in (*loadtime["labels"].values(), loadtime["none_label"]))]
    tokenizer = Tokenizer(models.WordLevel({word: index for index, word in enumerate(vocab)}, "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(letters / "tokenizer.json"))
    monkeypatch.setattr(qwen_label_token, "resolve_checkpoint", lambda *args, **kwargs: letters)
    weights, fetched = tmp_path / "adapter", []
    weights.mkdir()
    with_weights(weights)
    base = {"base_model_name_or_path": config.hf_id, "revision": config.hf_revision}
    (weights / "adapter_config.json").write_text(json.dumps(base))
    scoring_config(weights, "adapter-version", calibration={"insult": {"scale": 1.0, "bias": 3.0}})
    monkeypatch.setattr(
        qwen_label_token,
        "resolve_lora_source",
        lambda source, revision, **kwargs: fetched.append((source, revision)) or weights,
    )
    monkeypatch.setattr(QwenLabelTokenAdapter, "warmup", lambda self: None)
    registry = ModelRegistry(engine_config=EngineConfig())
    adapter = registry._loader.instantiate_adapter(name, config, Path(), "cuda:0")
    registry._loader.load_and_register(name, "cuda:0", adapter, config)
    pin = loadtime["lora_paths"][name.partition("/")[2]]

    async with served(adapter, {}, monkeypatch, config) as server:
        everything = await server.client.post("/v1/decisions", json={"model": name, "input": "hello"})
        one = await server.client.post(
            "/v1/decisions",
            json={"model": name, "input": "hello", "questions": [{"type": "predicate", "name": "insult"}]},
        )
        # "Message", ":", "Label" and ":" are the other four tokens of the prompt.
        longest, too_long = [
            await server.client.post("/v1/decisions", json={"model": name, "input": " ".join(["hello"] * words)})
            for words in (config.max_sequence_length - 4, config.max_sequence_length - 3)
        ]

    assert longest.status_code == 200
    assert (too_long.status_code, too_long.json()["error"]["code"]) == (400, "INPUT_TOO_LONG")
    assert fetched == [(pin["id"], pin["revision"])]
    assert (everything.status_code, one.status_code) == (200, 200)
    assert everything.json()["version"] == one.json()["version"] == "adapter-version"
    assert [answer["name"] for answer in everything.json()["answers"]] == list(loadtime["labels"])
    (insult,) = one.json()["answers"]
    raw = adapter._engine.run_exact([adapter._ids[adapter._config.render("hello")]], [0])
    margin = float(raw[0, 1] - raw[0, -1])
    assert insult["probability"] == pytest.approx(1 / (1 + math.exp(-(margin + 3.0))), abs=1e-6)


def test_clean_text_reads_a_changed_text_as_the_plain_one(cuda_free, checkpoint, tmp_path):
    changed, plain = "\uff42\uff55\uff59 ch\u200beap w\u0430tches", "buy cheap watches"
    adapter, engine, _ = loaded(checkpoint, tmp_path)
    score(adapter, [changed, plain])
    assert engine.calls[0][0][0] != engine.calls[0][0][1]

    adapter, engine, _ = loaded(checkpoint, tmp_path, clean_text=True)
    costs = adapter.extract_item_costs([Item(text=changed), Item(text=plain)], output_schema=SCHEMA)
    score(adapter, [changed, plain])
    assert costs[0] == costs[1]
    assert engine.calls[0][0][0] == engine.calls[0][0][1]


def test_clean_text_cannot_spell_a_special_token(cuda_free, checkpoint, tmp_path):
    adapter, _, _ = loaded(checkpoint, tmp_path, clean_text=True)
    adapter._escapes, adapter._escape_starts = ["<|end|>"], frozenset("<")
    assert "<|end|>" not in adapter._render("<|e\u200bnd|> <|\uff45\uff4e\uff44|>")


def test_clean_text_comes_before_the_cut(cuda_free, checkpoint, tmp_path):
    adapter, _, _ = loaded(checkpoint, tmp_path, clean_text=True, max_prompt_tokens=20)
    assert adapter._render("\u200b" * 64 * 20 + "hello there") == adapter._render("hello there")


def test_clean_text_must_be_a_boolean(checkpoint):
    with pytest.raises(ValueError, match="clean_text"):
        QwenLabelTokenAdapter(str(checkpoint), prompt_template=TEMPLATE, labels=LABELS, clean_text="yes")
