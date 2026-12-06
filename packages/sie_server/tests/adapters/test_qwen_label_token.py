"""The in-process label-token adapter's LoRA slots, leases and shared forwards, against a recording engine."""

import contextlib
import json
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from sie_server.adapters import _qwen3_5_fast as fast
from sie_server.adapters.decision import qwen_label_token
from sie_server.adapters.decision.qwen_label_token import QwenLabelTokenAdapter
from sie_server.adapters.lora import LoraUnavailableError
from sie_server.core.loader import reject_unknown_loadtime_options
from sie_server.core.worker.model_worker import _per_request_lora_limit
from sie_server.types.inputs import InvalidInputError, Item
from sie_server.types.responses import ErrorCode
from tokenizers import Tokenizer, models, pre_tokenizers

TEMPLATE = "Message: {text}\nLabel:"
LABELS = {"spam": " SPAM", "harassment": " HARASS"}
WORDS = ["Message", ":", "Label", "x", "buy", "cheap", "watches", "now", "you", "are", "awful", "hello", "fine"]
SCHEMA = {"q0": {"type": "noul", "name": "spam"}, "q1": {"type": "noul", "name": "harassment"}}
HIDDEN = 4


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
        adapter.load_lora(name, source=str(sources[name]))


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
        ({"linear": "bf16", "lora_paths": {"a": "acme/a"}}, "fp8_triton"),
        ({"linear": "fp8_triton", "lora_paths": {"a": "acme/a"}, "max_loaded_loras": 257}, "max_loaded_loras"),
        ({"linear": "fp8_triton", "lora_paths": {"a b": "acme/a"}}, "served names"),
        ({"linear": "fp8_triton", "lora_paths": {"a": "b", "b": "acme/b"}}, "shadow"),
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
            "lora_paths": {"a": "acme/policy-a"},
            "lora_revisions": {"acme/policy-a": "a" * 40},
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


def test_a_lora_is_fetched_with_its_head_at_its_revision(cuda_free, checkpoint, tmp_path, monkeypatch):
    adapter, _, sources = loaded(checkpoint, tmp_path)
    fetched = []

    def resolve(source, revision=None, *, optional=()):
        fetched.append((source, revision, optional))
        return sources["a"]

    monkeypatch.setattr(qwen_label_token, "resolve_lora_source", resolve)

    assert adapter.fetch_lora("a") == str(sources["a"])
    assert fetched == [(str(sources["a"]), None, ("head.pt", "label_tokens.json"))]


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
        pass

    def run(self, rows, adapters=None):
        return None


def test_warm_up_primes_a_row_longer_than_the_largest_graph(cuda_free, checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(fast, "PackedGraphs", Graphs)
    _, engine, _ = loaded(
        checkpoint, tmp_path, max_seq_length=512, max_forward_tokens=2048, graph_tokens=[128, 256], reuse_prefix=False
    )

    assert engine.primed == 512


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


def test_a_graph_bucket_holds_a_one_token_row_behind_a_long_shared_prefix():
    bucket = fast.Bucket(128, 128 // 3 + 8, 64, torch.device("cpu"), prefix=20)

    assert bucket.fits([[0]])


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
