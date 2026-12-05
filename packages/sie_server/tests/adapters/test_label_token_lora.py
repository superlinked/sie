"""Per-request LoRA on the one-pass label-token decision adapter, against a tiny causal LM."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import transformers
from sie_server.adapters.decision.base import MAX_FORWARD_ROWS
from sie_server.adapters.lora import LoraUnavailableError
from sie_server.adapters.sglang import decision
from sie_server.adapters.sglang.label_token import SGLangLabelTokenAdapter
from sie_server.core.loader import reject_unknown_loadtime_options
from sie_server.core.worker.model_worker import _dispatch_width, _per_request_lora_limit
from sie_server.types.inputs import Item
from tokenizers import Tokenizer, models, pre_tokenizers

TEMPLATE = "Message: {text}\nLabel:"
LABELS = {"spam": " SPAM", "harassment": " HARASS"}
WORDS = ["Message", ":", "Label", "x", "buy", "cheap", "watches", "now", "you", "are", "awful"]
SCHEMA = {"q0": {"type": "noul", "name": "spam"}, "q1": {"type": "noul", "name": "harassment"}}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("label-token-lora") / "checkpoint"
    path.mkdir()
    vocab = {"[UNK]": 0, **{word: index + 1 for index, word in enumerate(WORDS)}}
    for token in ("SPAM", "HARASS", "NONE"):
        vocab[token] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]"})
    )
    torch.manual_seed(1115)
    config = transformers.LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
    )
    transformers.LlamaForCausalLM(config).eval().save_pretrained(str(path))
    model = transformers.LlamaForCausalLM.from_pretrained(str(path)).eval()
    hf_tokenizer = transformers.AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    label_ids = [
        hf_tokenizer.encode("Label:" + token, add_special_tokens=False)[-1] for token in (*LABELS.values(), " NONE")
    ]
    return SimpleNamespace(path=path, model=model, tokenizer=hf_tokenizer, label_ids=label_ids, vocab=len(vocab))


class Engine:
    """SGLang's label readout with a per-adapter ``lm_head`` delta: each LoRA has its own label rows."""

    def __init__(self, checkpoint):
        self.model = checkpoint.model
        generator = torch.Generator().manual_seed(7)
        self.head_delta = {
            name: torch.randn(checkpoint.vocab, generator=generator, dtype=torch.float64) * 2 for name in ("a", "b")
        }
        self.payloads = []
        self.mounted = {}

    def mount(self, prefix, adapter):
        self.mounted[prefix] = adapter

    def close(self):
        pass

    def logits(self, ids, lora):
        with torch.inference_mode():
            logits = self.model(torch.tensor([ids])).logits[0, -1].double()
        return logits + self.head_delta[lora] if lora is not None else logits

    def post(self, url, *, json, timeout):
        _ = timeout
        assert url.endswith("/generate")
        self.payloads.append(json)
        loras = json.get("lora_path") or [None] * len(json["input_ids"])
        results = []
        for ids, selected, lora in zip(json["input_ids"], json["token_ids_logprob"], loras, strict=True):
            logprobs = self.logits(ids, lora).log_softmax(-1)
            readout = [[float(logprobs[token]), token] for token in selected]
            results.append({"meta_info": {"prompt_tokens": len(ids), "output_token_ids_logprobs": [readout]}})
        return Mock(json=Mock(return_value=results), raise_for_status=Mock())


def loaded(checkpoint, monkeypatch, **options):
    adapter = SGLangLabelTokenAdapter(
        "acme/policy-classifier",
        prompt_template=TEMPLATE,
        labels=LABELS,
        none_label=" NONE",
        max_lora_rank=8,
        lora_target_modules=["all"],
        mem_fraction_static=0.8,
        **{
            "lora_paths": {"a": "acme/policy-a", "b": "acme/policy-b", "cold": "acme/policy-cold"},
            "preload_loras": ["a", "b"],
            "max_loras_per_batch": 3,
            **options,
        },
    )
    engine = Engine(checkpoint)
    adapter._engine = SimpleNamespace(
        server_url="http://localhost:30000", _check_loaded=Mock(), load=Mock(), unload=Mock()
    )
    monkeypatch.setattr(decision, "resolve_checkpoint", lambda *args, **kwargs: checkpoint.path)
    monkeypatch.setattr(decision.requests, "Session", lambda: engine)
    adapter.load("cuda:0")
    adapter._lora.started()
    return adapter, engine


def expected(checkpoint, engine, text, lora):
    ids = checkpoint.tokenizer.encode(TEMPLATE.replace("{text}", text), add_special_tokens=False)
    probabilities = engine.logits(ids, lora)[checkpoint.label_ids].softmax(0).tolist()
    return dict(zip(LABELS, probabilities, strict=False))


def test_the_adapter_selects_lora_per_request_up_to_the_engine_limit(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch, max_concurrent_dispatch=4)
    assert adapter.supports_lora()
    assert adapter.max_loras_per_batch() == 3
    assert _per_request_lora_limit(adapter) == 3
    assert _dispatch_width(adapter) == 4


@pytest.mark.parametrize("width", [0, -1, True, 2.0])
def test_dispatch_width_must_be_a_positive_integer(width):
    with pytest.raises(ValueError, match="max_concurrent_dispatch"):
        SGLangLabelTokenAdapter("acme/x", prompt_template=TEMPLATE, labels=LABELS, max_concurrent_dispatch=width)


@pytest.mark.parametrize("lora", ["a", "b", None])
def test_each_call_scores_with_its_own_lora_and_label_rows(checkpoint, monkeypatch, lora):
    adapter, engine = loaded(checkpoint, monkeypatch)
    texts = ["buy cheap watches now", "you are awful"]
    options = {"lora": lora} if lora is not None else None
    output = adapter.extract([Item(text=text) for text in texts], output_schema=SCHEMA, options=options)
    payload = engine.payloads[-1]
    if lora is None:
        assert "lora_path" not in payload
    else:
        assert payload["lora_path"] == [lora] * len(texts)
    for item, text in zip(output.data, texts, strict=True):
        want = expected(checkpoint, engine, text, lora)
        assert item["q0"]["noul"] == pytest.approx(want["spam"], abs=1e-12)
        assert item["q1"]["noul"] == pytest.approx(want["harassment"], abs=1e-12)


def test_adapters_of_one_base_score_the_same_text_differently(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch)
    scores = {
        lora: adapter.extract([Item(text="buy cheap watches now")], output_schema=SCHEMA, options={"lora": lora}).data[
            0
        ]["q0"]["noul"]
        for lora in ("a", "b")
    }
    assert scores["a"] != pytest.approx(scores["b"], abs=1e-6)


def test_a_lora_that_is_not_loaded_or_not_declared_is_refused(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch)
    item = [Item(text="buy cheap watches now")]
    with pytest.raises(LoraUnavailableError):
        adapter.extract(item, output_schema=SCHEMA, options={"lora": "cold"})
    with pytest.raises(LoraUnavailableError):
        adapter.set_active_lora("cold")
    with pytest.raises(ValueError, match="not declared"):
        adapter.extract(item, output_schema=SCHEMA, options={"lora": "elsewhere"})
    assert engine.payloads == []


def test_batching_cost_ignores_the_lora_selection(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch)
    items = [Item(text="buy cheap watches now")]
    assert adapter.extract_item_costs(items, output_schema=SCHEMA, options={"lora": "a"}) == (
        adapter.extract_item_costs(items, output_schema=SCHEMA)
    )


@pytest.mark.parametrize(("width", "pool"), [(1, 10), (64, 64)])
def test_the_engine_connection_pool_holds_every_call_in_flight(checkpoint, monkeypatch, width, pool):
    _, engine = loaded(checkpoint, monkeypatch, max_concurrent_dispatch=width)
    assert engine.mounted["http://"]._pool_maxsize == pool


def test_a_profile_may_declare_every_runtime_lora_option():
    reject_unknown_loadtime_options(
        SGLangLabelTokenAdapter,
        {
            "lora_paths": {"a": "acme/policy-a"},
            "preload_loras": [],
            "lora_revisions": {"acme/policy-a": "a" * 40},
            "max_loras_per_batch": 4,
            "max_loaded_loras": 8,
            "max_lora_rank": 8,
            "lora_target_modules": ["all"],
            "max_concurrent_dispatch": 4,
            "disable_piecewise_cuda_graph": False,
        },
        model_name="acme/policy-classifier",
    )


@pytest.mark.parametrize("value", [None, False, True])
def test_a_profile_may_turn_prefill_cuda_graphs_back_on(value):
    adapter = SGLangLabelTokenAdapter(
        "acme/policy-classifier", prompt_template=TEMPLATE, labels=LABELS, disable_piecewise_cuda_graph=value
    )
    assert adapter._engine._disable_piecewise_cuda_graph is (True if value is None else value)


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


def test_a_mixed_lora_batch_is_scored_in_one_engine_call(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch)
    texts_by_lora = [("a", ["buy cheap watches now", "hello"]), ("b", ["you are awful"]), (None, ["fine"])]
    solo = [adapter.extract(**group).data for group in _groups(texts_by_lora)]
    engine.payloads.clear()

    groups = _groups(texts_by_lora)
    adapter.prime_extract_groups(groups)

    assert len(engine.payloads) == 1
    assert engine.payloads[0]["lora_path"] == ["a", "a", "b", None]
    assert [adapter.extract(**group).data for group in groups] == solo
    assert len(engine.payloads) == 1
    assert adapter.extract_groups_share_one_call()


def test_a_group_whose_lora_is_not_loaded_is_left_to_its_own_call(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch)
    groups = _groups([("a", ["hello"]), ("b", ["fine"]), ("cold", ["late"])])

    adapter.prime_extract_groups(groups)

    assert len(engine.payloads) == 1
    assert engine.payloads[0]["lora_path"] == ["a", "b"]
    with pytest.raises(LoraUnavailableError):
        adapter.extract(**groups[2])


def test_an_item_is_tokenized_once_for_its_cost_and_its_scores(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch)
    expected = adapter.extract([Item(text="buy cheap watches now")], output_schema=SCHEMA).data
    adapter, _ = loaded(checkpoint, monkeypatch)
    items = [Item(text="buy cheap watches now")]

    adapter.extract_item_costs(items, output_schema=SCHEMA)
    assert adapter.extract(items, output_schema=SCHEMA).data == expected

    info = adapter._tokenizer._encode.cache_info()
    assert (info.misses, info.hits) == (1, 1)


def test_the_tokenizer_still_counts_input_tokens(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch)
    items = [Item(text="buy cheap watches now")]

    assert adapter._tokenizer("hello world") == adapter._tokenizer._tokenizer("hello world")
    assert adapter.count_input_tokens(items) is not None


def test_a_long_text_is_not_kept_by_the_encode_cache(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch)
    tokenizer = adapter._tokenizer._tokenizer
    calls = []
    real_encode = tokenizer.encode
    monkeypatch.setattr(tokenizer, "encode", lambda *args, **kwargs: calls.append(args) or real_encode(*args, **kwargs))
    long_text = "word " * 200

    assert adapter._tokenizer.encode(long_text) == adapter._tokenizer.encode(long_text)
    assert adapter._tokenizer._encode.cache_info().currsize == 0
    assert len(calls) == 2


def test_unload_drops_the_encode_cache(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch)
    tokenizer = adapter._tokenizer
    tokenizer.encode("hello")
    assert tokenizer._encode.cache_info().currsize == 1

    adapter.unload()

    assert tokenizer._encode.cache_info().currsize == 0


@pytest.mark.parametrize("add_special_tokens", [True, False])
def test_the_backend_encode_gives_the_tokenizers_ids(checkpoint, monkeypatch, add_special_tokens):
    adapter, _ = loaded(checkpoint, monkeypatch)
    tokenizer = adapter._tokenizer._tokenizer
    for text in ["Message: buy cheap watches now\nLabel:", "hello", " spaced  out ", "ünïcödé text"]:
        assert adapter._tokenizer.encode(text, add_special_tokens=add_special_tokens) == tokenizer.encode(
            text, add_special_tokens=add_special_tokens
        )


def _parity_corpus() -> list[str]:
    words = ["buy", "cheap", "watches", "now", "you", "are", "awful", "hello", "refund", "order", "naïve", "café"]
    texts = [" ".join(words[(i * 7 + j * 5) % len(words)] for j in range(1 + i % 16)) for i in range(48)]
    texts += [
        "",
        " ",
        "  leading",
        "trailing  ",
        "\ttab\tseparated\t",
        "line\nbreak\r\nwindows",
        "emoji 😀🎉👍🏽 family 👨\u200d👩\u200d👧",
        "中文测试\uff0c含标点。",
        "日本語のテキスト",
        "한국어 문장",
        "mixed English 和 中文 with 😀",
        "ünïcödé ñ ç ß ø",
        "zero\u200bwidth and combining é",
        "Message: buy cheap watches now\nLabel:",
        "Label: SPAM",
        "Label: HARASS",
        "Label: NONE",
        " SPAM",
        " NONE",
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>",
        "<|im_end|>",
        "text<|im_end|>text",
        "<custom_word> inside <custom_word>",
        "1234567890 3.14159 -42",
        "URL https://example.com/a?b=c&d=e",
        "a" * 300,
    ]
    return texts


@pytest.fixture(scope="module")
def bpe_tokenizer():
    from tokenizers import decoders, trainers

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(_parity_corpus() * 3, trainer=trainer)
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer)
    endoftext = "<|endoftext|>"
    fast.add_special_tokens({"bos_token": endoftext, "eos_token": endoftext, "cls_token": endoftext})
    fast.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    fast.add_tokens(["<custom_word>"])
    return fast


@pytest.mark.parametrize("add_special_tokens", [True, False])
def test_the_backend_encode_matches_the_tokenizer_on_a_varied_corpus(bpe_tokenizer, add_special_tokens):
    proxy = decision._EncodeOnce(bpe_tokenizer)
    for text in _parity_corpus():
        assert proxy.encode(text, add_special_tokens=add_special_tokens) == bpe_tokenizer.encode(
            text, add_special_tokens=add_special_tokens
        ), text


def test_a_tokenizer_with_truncation_set_is_encoded_through_its_wrapper(bpe_tokenizer):
    proxy = decision._EncodeOnce(bpe_tokenizer)
    bpe_tokenizer.backend_tokenizer.enable_truncation(max_length=4)
    try:
        assert proxy.encode("buy cheap watches now you are awful") == bpe_tokenizer.encode(
            "buy cheap watches now you are awful"
        )
    finally:
        bpe_tokenizer.backend_tokenizer.no_truncation()


def test_a_shared_call_stays_within_one_forwards_limits(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch)
    texts_by_lora = [(lora, [f"message number {index}"]) for index, lora in enumerate(["a", "b", None] * 4)]
    solo = [adapter.extract(**group).data for group in _groups(texts_by_lora)]
    engine.payloads.clear()

    groups = _groups(texts_by_lora)
    adapter.prime_extract_groups(groups)

    assert len(engine.payloads) > 1
    for payload in engine.payloads:
        lengths = [len(ids) for ids in payload["input_ids"]]
        assert len(lengths) <= MAX_FORWARD_ROWS
        assert max(lengths) * len(lengths) <= adapter._max_forward_tokens
    assert [adapter.extract(**group).data for group in groups] == solo


def test_warmup_runs_every_batch_size_again_spread_over_the_loaded_loras(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch)

    adapter.warmup()

    base = [payload for payload in engine.payloads if "lora_path" not in payload]
    mixed = [payload for payload in engine.payloads if "lora_path" in payload]
    assert base
    assert [len(payload["input_ids"]) for payload in mixed] == [len(payload["input_ids"]) for payload in base]
    assert {name for payload in mixed for name in payload["lora_path"]} == {"a", "b"}
    assert all(len(set(payload["lora_path"])) <= adapter.max_loras_per_batch() for payload in mixed)
    assert mixed[-1]["lora_path"][:2] == ["a", "b"]


def test_warmup_mixes_no_more_loras_than_one_engine_batch_takes(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch, max_loras_per_batch=1)

    adapter.warmup()

    mixed = [payload for payload in engine.payloads if "lora_path" in payload]
    assert mixed
    assert all(len(set(payload["lora_path"])) == 1 for payload in mixed)


def test_warmup_counts_aliases_of_one_lora_once_against_the_batch_limit(checkpoint, monkeypatch):
    adapter, engine = loaded(
        checkpoint,
        monkeypatch,
        lora_paths={"a": "acme/policy-a", "alias-a": "acme/policy-a", "b": "acme/policy-b"},
        preload_loras=["a", "alias-a", "b"],
        max_loras_per_batch=2,
    )

    adapter.warmup()

    mixed = [payload for payload in engine.payloads if "lora_path" in payload]
    assert len(set(mixed[-1]["lora_path"])) == 2
