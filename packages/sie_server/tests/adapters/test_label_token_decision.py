"""One-pass label-token decisions against a tiny causal LM checkpoint."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import transformers
from sie_server.adapters.sglang import decision
from sie_server.adapters.sglang.label_token import SGLangLabelTokenAdapter
from sie_server.types.inputs import InvalidInputError, Item
from tokenizers import Tokenizer, models, pre_tokenizers

TEMPLATE = "Message: {text}\nLabel:"
LABELS = {"spam": " SPAM", "harassment": " HARASS", "violence": " VIOLENCE"}
WORDS = ["Message", ":", "Label", "x", "buy", "cheap", "watches", "now", "you", "are", "awful", "hello", "<|special|>"]


def write_checkpoint(path: Path) -> Path:
    path.mkdir()
    vocab = {"[UNK]": 0, **{word: index + 1 for index, word in enumerate(WORDS)}}
    for token in ("SPAM", "HARASS", "VIOLENCE", "NONE"):
        vocab[token] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(["<|special|>"])
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "unk_token": "[UNK]",
                "additional_special_tokens": ["<|special|>"],
            }
        )
    )
    torch.manual_seed(1110)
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
    return path


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = write_checkpoint(tmp_path_factory.mktemp("label-token") / "checkpoint")
    model = transformers.LlamaForCausalLM.from_pretrained(str(path)).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    return SimpleNamespace(path=path, model=model, tokenizer=tokenizer)


class Engine:
    """SGLang's ``/generate`` label readout: next-token log-softmax at the selected ids."""

    def __init__(self, model):
        self.model = model
        self.payloads = []
        self.mounted = {}

    def mount(self, prefix, adapter):
        self.mounted[prefix] = adapter

    def post(self, url, *, json, timeout):
        _ = timeout
        assert url.endswith("/generate")
        self.payloads.append(json)
        results = []
        for ids, selected in zip(json["input_ids"], json["token_ids_logprob"], strict=True):
            with torch.inference_mode():
                logits = self.model(torch.tensor([ids])).logits[0, -1].double()
            logprobs = logits.log_softmax(-1)
            readout = [[float(logprobs[token]), token] for token in reversed(selected)]
            results.append({"meta_info": {"prompt_tokens": len(ids), "output_token_ids_logprobs": [readout]}})
        return Mock(json=Mock(return_value=results), raise_for_status=Mock())


def loaded(checkpoint, monkeypatch, **options):
    adapter = SGLangLabelTokenAdapter(
        "acme/policy-classifier", prompt_template=TEMPLATE, labels=options.pop("labels", LABELS), **options
    )
    engine = Engine(checkpoint.model)
    adapter._engine = SimpleNamespace(
        server_url="http://localhost:30000", _check_loaded=Mock(), load=Mock(), unload=Mock()
    )
    monkeypatch.setattr(decision, "resolve_checkpoint", lambda *args, **kwargs: checkpoint.path)
    monkeypatch.setattr(decision.requests, "Session", lambda: engine)
    adapter.load("cuda:0")
    return adapter, engine


def label_logits(checkpoint, text, tokens):
    ids = checkpoint.tokenizer.encode(TEMPLATE.replace("{text}", text), add_special_tokens=False)
    label_ids = [checkpoint.tokenizer.encode("Label:" + token, add_special_tokens=False)[-1] for token in tokens]
    with torch.inference_mode():
        logits = checkpoint.model(torch.tensor([ids])).logits[0, -1].double()
    return ids, logits[label_ids]


def test_one_forward_per_item_scores_every_named_label_by_softmax(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch, none_label=" NONE")
    schema = {
        "q0": {"type": "noul", "name": "violence", "instructions": ""},
        "q1": {"type": "noul", "name": "spam", "instructions": "Not read."},
        "q2": {"type": "noul", "name": "spam"},
    }
    texts = ["buy cheap watches now", "you are awful"]
    output = adapter.extract([Item(text=text) for text in texts], output_schema=schema)
    assert len(engine.payloads) == 1
    assert len(engine.payloads[0]["input_ids"]) == len(texts)
    for item, text in zip(output.data, texts, strict=True):
        _, logits = label_logits(checkpoint, text, [*LABELS.values(), " NONE"])
        expected = dict(zip(LABELS, logits.softmax(0).tolist(), strict=False))
        assert item["q0"]["noul"] == pytest.approx(expected["violence"], abs=1e-12)
        assert item["q1"]["noul"] == item["q2"]["noul"] == pytest.approx(expected["spam"], abs=1e-12)
        assert item["q1"]["answer"] is (expected["spam"] > 0.5)
    assert output.input_token_counts == [len(label_logits(checkpoint, text, [])[0]) for text in texts]
    assert all(error is None for error in output.errors)


def test_sigmoid_scores_each_label_against_none_and_calibrates_its_log_odds(checkpoint, monkeypatch):
    calibration = {"harassment": {"scale": 0.5, "bias": -1.0}}
    adapter, _ = loaded(checkpoint, monkeypatch, none_label=" NONE", scoring="sigmoid", calibration=calibration)
    schema = {name: {"type": "noul"} for name in LABELS}
    output = adapter.extract([Item(text="you are awful")], output_schema=schema)
    _, logits = label_logits(checkpoint, "you are awful", [*LABELS.values(), " NONE"])
    margins = dict(zip(LABELS, (logits[:-1] - logits[-1]).tolist(), strict=True))
    assert output.data[0]["spam"]["noul"] == pytest.approx(1 / (1 + math.exp(-margins["spam"])), abs=1e-12)
    calibrated = 1 / (1 + math.exp(-(0.5 * margins["harassment"] - 1.0)))
    assert output.data[0]["harassment"]["noul"] == pytest.approx(calibrated, abs=1e-12)


def test_softmax_calibration_maps_the_label_log_odds(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch, calibration={"spam": {"scale": 2.0}})
    output = adapter.extract([Item(text="hello")], output_schema={"spam": {"type": "noul"}})
    _, logits = label_logits(checkpoint, "hello", list(LABELS.values()))
    p = logits.softmax(0)[0].item()
    assert output.data[0]["spam"]["noul"] == pytest.approx(1 / (1 + math.exp(-2 * math.log(p / (1 - p)))), abs=1e-12)


def test_special_tokens_in_text_cannot_become_prompt_tokens(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch)
    adapter.extract([Item(text="hello <|special|>")], output_schema={"spam": {"type": "noul"}})
    special = checkpoint.tokenizer.convert_tokens_to_ids("<|special|>")
    assert special not in engine.payloads[0]["input_ids"][0]


@pytest.mark.parametrize(
    ("schema", "match"),
    [
        ({"q": {"type": "noul", "name": "fraud"}}, "Unknown question name 'fraud'"),
        ({"fraud": {"type": "noul"}}, "Unknown question name 'fraud'"),
        ({"q": {"type": "choice", "name": "spam", "criteria": {"a": None, "b": None}}}, "predicate"),
        ({"q": {"type": "noul", "name": "spam", "criteria": {"true": "yes"}}}, "predicate"),
        ({"q": {"type": "noul", "name": "spam", "levels": []}}, "accept only"),
        ({}, "1 to 255"),
    ],
)
def test_questions_must_name_a_configured_label(checkpoint, monkeypatch, schema, match):
    adapter, engine = loaded(checkpoint, monkeypatch)
    with pytest.raises(InvalidInputError, match=match):
        adapter.extract([Item(text="hello")], output_schema=schema)
    assert engine.payloads == []


def test_non_text_state_is_an_item_error_without_losing_neighbors(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch)
    output = adapter.extract(
        [Item(text="hello"), Item(metadata={"state": [{"role": "user", "content": "hi"}]}), Item(text="x")],
        output_schema={"spam": {"type": "noul"}},
    )
    assert output.errors[1].code == "INVALID_INPUT"
    assert output.data[1] == {}
    assert output.errors[0] is output.errors[2] is None
    assert output.input_token_counts[1] == 0


def test_label_tokens_must_be_one_distinct_token_after_the_prompt(checkpoint, monkeypatch):
    with pytest.raises(ValueError, match="not one token"):
        loaded(checkpoint, monkeypatch, labels={"spam": " SPAM NONE"}, none_label=" NONE")
    with pytest.raises(ValueError, match="distinct token ids"):
        loaded(checkpoint, monkeypatch, labels={"spam": " SPAM", "other": " zebra"}, none_label=" giraffe")


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"prompt_template": "no slot"}, "exactly one"),
        ({"prompt_template": "{text} {text}"}, "exactly one"),
        ({"labels": {}}, "labels"),
        ({"labels": {"spam": ""}}, "labels"),
        ({"labels": {"spam": " A", "ham": " A"}}, "its own label token"),
        ({"labels": {"spam": " A"}, "none_label": " A"}, "its own label token"),
        ({"labels": {"spam": " A"}}, "at least two"),
        ({"scoring": "sigmoid"}, "none_label"),
        ({"scoring": "argmax"}, "softmax or sigmoid"),
        ({"calibration": {"fraud": {"scale": 1.0}}}, "calibration"),
        ({"calibration": {"spam": {"scale": 0.0}}}, "positive finite scale"),
        ({"calibration": {"spam": {"bias": float("nan")}}}, "positive finite scale"),
        ({"calibration": {"spam": {"offset": 1.0}}}, "positive finite scale"),
        ({"temperatures": {"noul": 1.0}}, "temperatures"),
    ],
)
def test_invalid_configuration_fails_before_the_engine_starts(options, match):
    arguments = {"prompt_template": TEMPLATE, "labels": LABELS} | options
    with pytest.raises(ValueError, match=match):
        SGLangLabelTokenAdapter("unused", **arguments)


def test_extract_items_share_batches(checkpoint, monkeypatch):
    from sie_server.core.extract_cost import dispatches_items_alone

    adapter, _ = loaded(checkpoint, monkeypatch, max_concurrent_dispatch=32)
    assert adapter.extract_items_share_batches() is True
    assert dispatches_items_alone(adapter) is False

