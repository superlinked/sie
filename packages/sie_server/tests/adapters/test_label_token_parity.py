"""One scoring config and the same label logits through both label-token adapters' own scoring."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sie_server.adapters import _qwen3_5_fast as fast
from sie_server.adapters.decision import qwen_label_token
from sie_server.adapters.decision.qwen_label_token import QwenLabelTokenAdapter
from sie_server.adapters.sglang import decision
from sie_server.adapters.sglang.label_token import SGLangLabelTokenAdapter
from sie_server.types.inputs import Item
from tokenizers import Tokenizer, models, pre_tokenizers

TEMPLATE = "Message: {text}\nLabel:"
LABELS = {"spam": " SPAM", "harassment": " HARASS", "violence": " VIOLENCE"}
VOCAB = ["[UNK]", "Message", ":", "Label", "buy", "now", "you", "are", "awful", "SPAM", "HARASS", "VIOLENCE", "NONE"]
CALIBRATION = {"spam": {"scale": 0.7, "bias": -0.4}, "violence": {"scale": 1.8}}
SEGMENTS = {"chat": ["spam", "harassment"], "comment": ["violence", "spam", "harassment"]}


def vocabulary_logits(ids):
    """Next-token logits over the whole vocabulary that depend on the row, spread far enough to saturate some labels."""
    generator = torch.Generator().manual_seed(sum((index + 1) * token for index, token in enumerate(ids)))
    return torch.randn(len(VOCAB), generator=generator, dtype=torch.float64) * 8


class InProcessEngine:
    def __init__(self, model):
        self.m = model
        self.prime = self.set_prefix = lambda *args: None

    def run_exact(self, rows, adapters=None):
        return torch.stack([vocabulary_logits(row)[list(self.m.label_ids)] for row in rows]).float()


def sglang_response(url, *, json, timeout):
    """``/generate``'s label readout: log-probabilities over the vocabulary, in an order of its own."""
    results = []
    for ids, selected in zip(json["input_ids"], json["token_ids_logprob"], strict=True):
        logprobs = vocabulary_logits(ids).log_softmax(-1)
        readout = [[float(logprobs[token]), token] for token in reversed(selected)]
        results.append({"meta_info": {"prompt_tokens": len(ids), "output_token_ids_logprobs": [readout]}})
    return Mock(json=Mock(return_value=results), raise_for_status=Mock())


@pytest.fixture
def both(tmp_path, monkeypatch):
    tokenizer = Tokenizer(models.WordLevel({word: index for index, word in enumerate(VOCAB)}, "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]"})
    )
    monkeypatch.setattr(qwen_label_token, "resolve_checkpoint", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(decision, "resolve_checkpoint", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(
        fast,
        "Model",
        lambda directory, label_ids, device, linear: SimpleNamespace(label_ids=label_ids, head=torch.zeros(1)),
    )
    monkeypatch.setattr(fast, "Engine", InProcessEngine)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(decision.requests, "Session", lambda: SimpleNamespace(post=sglang_response, mount=Mock()))

    def load(file, **options):
        if file is not None:
            config = {"format_id": "label-token-scoring-v1", "version": "policy-v3", **file}
            (tmp_path / "decision_config.json").write_text(json.dumps(config))
        common = {"prompt_template": TEMPLATE, "labels": LABELS, "max_seq_length": 64, **options}
        sglang = SGLangLabelTokenAdapter("acme/policy", **common)
        sglang._engine = SimpleNamespace(server_url="http://engine", _check_loaded=Mock(), load=Mock(), unload=Mock())
        in_process = QwenLabelTokenAdapter("acme/policy", **common)
        for adapter in (sglang, in_process):
            adapter.load("cuda:0")
        return sglang, in_process

    return load


ITEMS = [
    Item(text=text, metadata=metadata)
    for text in ("buy now", "you are awful", "you are awful now", "")
    for metadata in (None, {"segment": "chat"}, {"segment": "comment"}, {"segment": "sms"}, {"segment": ["chat"]})
] + [
    Item(text="now " * 100, metadata={"segment": "chat"}),
    Item(text="now " * 2000, metadata={"segment": "chat"}),
    Item(text="now " * 100),
    Item(text="bad \ud800", metadata={"segment": "chat"}),
    Item(text="bad \ud800"),
    Item(metadata={"state": [{"role": "user", "content": "hi"}], "segment": "chat"}),
    Item(metadata={"state": "buy now"}),
]


@pytest.mark.parametrize(
    ("scoring", "none_label"), [("softmax", " NONE"), ("softmax", None), ("sigmoid", " NONE")], ids=str
)
@pytest.mark.parametrize(
    ("file", "calibration"),
    [
        ({"calibration": CALIBRATION, "segments": SEGMENTS}, None),
        ({"segments": SEGMENTS}, CALIBRATION),
        ({"segments": SEGMENTS}, None),
        ({"calibration": CALIBRATION}, None),
        ({}, CALIBRATION),
        (None, CALIBRATION),
        (None, None),
    ],
)
def test_both_adapters_answer_alike(both, scoring, none_label, file, calibration):
    sglang, in_process = both(file, scoring=scoring, none_label=none_label, calibration=calibration)
    schema = {"v": {"type": "noul", "name": "violence"}, "spam": {"type": "noul"}, "harassment": {"type": "noul"}}

    want = sglang.extract(ITEMS, output_schema=schema)
    got = in_process.extract(ITEMS, output_schema=schema)

    assert got.errors == want.errors
    assert got.input_token_counts == want.input_token_counts
    assert any(error is None for error in got.errors)
    for item, answers, expected, error in zip(ITEMS, got.data, want.data, got.errors, strict=True):
        if file is None and error is not None and "segment" not in (item.metadata or {}):
            # Without a scoring config a refused text is the item's error alone; the decision routes render both alike.
            assert answers == {}
            continue
        assert list(answers) == list(expected)
        for answer, reference in zip(answers.values(), expected.values(), strict=True):
            assert list(answer) == list(reference)
            assert answer == pytest.approx(reference, abs=1e-6)
    labeled = {"labels": ["violence", "spam"], "options": {"multi_label": True}}
    for row, reference in zip(
        in_process.extract(ITEMS, **labeled).classifications,
        sglang.extract(ITEMS, **labeled).classifications,
        strict=True,
    ):
        assert {c["label"]: c["score"] for c in row} == pytest.approx(
            {c["label"]: c["score"] for c in reference}, abs=1e-6
        )


@pytest.mark.parametrize(
    ("file", "calibration"),
    [
        ({"version": 'say "hi"'}, None),
        ({"threshold": 0.5}, None),
        ({"segments": {"chat": ["spam"]}}, None),
        ({"segments": {"chat": ["spam", "fraud"]}}, None),
        ({"segments": {}}, None),
        ({"calibration": {"fraud": {}}}, None),
        ({"calibration": {"spam": {"scale": -1.0}}}, None),
        ({"calibration": CALIBRATION}, CALIBRATION),
        ({"calibration": CALIBRATION}, {}),
    ],
)
def test_both_adapters_refuse_a_broken_scoring_config_with_the_same_message(both, file, calibration, monkeypatch):
    messages = []
    for adapter in (SGLangLabelTokenAdapter, QwenLabelTokenAdapter):
        load = adapter.load

        def recorded(self, device, load=load):
            try:
                load(self, device)
            except ValueError as error:
                messages.append(str(error))

        monkeypatch.setattr(adapter, "load", recorded)

    both(file, calibration=calibration)

    assert len(messages) == 2
    assert messages[0] == messages[1]
