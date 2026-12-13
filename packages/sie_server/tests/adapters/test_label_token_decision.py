"""One-pass label-token decisions against a tiny causal LM checkpoint."""

import importlib.util
import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import transformers
from sie_server.adapters.decision import label_scoring
from sie_server.adapters.decision.classification import classifications
from sie_server.adapters.sglang import decision, label_token
from sie_server.adapters.sglang.label_token import SGLangLabelTokenAdapter
from sie_server.api.decisions import MAX_ANSWERS
from sie_server.config.model import ModelConfig
from sie_server.core.extract_cost import dispatches_items_alone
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


def test_non_text_state_is_answered_as_an_input_error_without_losing_neighbors(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch)
    output = adapter.extract(
        [Item(text="hello"), Item(metadata={"state": [{"role": "user", "content": "hi"}]}), Item(text="x")],
        output_schema={"spam": {"type": "noul"}},
    )
    # Native extract keeps the item error; the answers carry it for the decision routes.
    assert [error and error.code for error in output.errors] == [None, "INVALID_INPUT", None]
    assert output.data[1]["spam"]["type"] == "input_error"
    assert output.data[1]["spam"]["code"] == "INVALID_INPUT"
    assert output.data[0]["spam"]["type"] == output.data[2]["spam"]["type"] == "noul"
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
        ({"extra_launch_args": ["--revision", "abc"]}, "omit --revision"),
        ({"extra_launch_args": ["--revision=abc"]}, "omit --revision"),
    ],
)
def test_invalid_configuration_fails_before_the_engine_starts(options, match):
    arguments = {"prompt_template": TEMPLATE, "labels": LABELS} | options
    with pytest.raises(ValueError, match=match):
        SGLangLabelTokenAdapter("unused", **arguments)


SCORING = {
    "format_id": "label-token-scoring-v1",
    "version": "policy-2026-12-01",
    "calibration": {"violence": {"scale": 1.5, "bias": 0.25}},
    "segments": {"chat": ["spam", "harassment"], "comment": ["spam", "harassment", "violence"]},
}


@pytest.fixture
def scored(checkpoint, tmp_path, monkeypatch):
    directory = tmp_path / "versioned"
    directory.mkdir()
    for path in checkpoint.path.iterdir():
        (directory / path.name).symlink_to(path)
    (directory / "decision_config.json").write_text(json.dumps(SCORING))
    return SimpleNamespace(path=directory, model=checkpoint.model, tokenizer=checkpoint.tokenizer)


def test_with_none_a_label_outside_the_segment_stays_in_the_softmax_and_is_answered_not_applicable(scored, monkeypatch):
    adapter, engine = loaded(scored, monkeypatch, none_label=" NONE")
    schema = {name: {"type": "noul"} for name in LABELS}
    output = adapter.extract([Item(text="you are awful", metadata={"segment": "chat"})], output_schema=schema)
    _, logits = label_logits(scored, "you are awful", [" SPAM", " HARASS", " VIOLENCE", " NONE"])
    expected = logits.softmax(0).tolist()
    answers = output.data[0]
    assert answers["spam"]["noul"] == pytest.approx(expected[0], abs=1e-12)
    assert answers["harassment"]["noul"] == pytest.approx(expected[1], abs=1e-12)
    assert answers["violence"] == {"type": "not_applicable", "version": "policy-2026-12-01"}
    assert {answer["version"] for answer in answers.values()} == {"policy-2026-12-01"}
    assert len(engine.payloads) == 1
    assert engine.payloads[0]["token_ids_logprob"][0] == list(adapter._code_ids)


def test_without_none_a_segment_chooses_among_its_own_labels(scored, monkeypatch):
    adapter, _ = loaded(scored, monkeypatch)
    schema = {name: {"type": "noul"} for name in LABELS}
    output = adapter.extract([Item(text="you are awful", metadata={"segment": "chat"})], output_schema=schema)
    _, logits = label_logits(scored, "you are awful", [" SPAM", " HARASS"])
    expected = logits.softmax(0).tolist()
    answers = output.data[0]
    assert answers["spam"]["noul"] == pytest.approx(expected[0], abs=1e-12)
    assert answers["harassment"]["noul"] == pytest.approx(expected[1], abs=1e-12)
    assert answers["violence"] == {"type": "not_applicable", "version": "policy-2026-12-01"}


def test_checkpoint_calibration_and_version_apply_per_segment(scored, monkeypatch):
    adapter, _ = loaded(scored, monkeypatch, none_label=" NONE")
    assert adapter.version == "policy-2026-12-01"
    output = adapter.extract(
        [Item(text="hello", metadata={"segment": "comment"})], output_schema={"violence": {"type": "noul"}}
    )
    _, logits = label_logits(scored, "hello", [" SPAM", " HARASS", " VIOLENCE", " NONE"])
    p = logits.softmax(0)[2].item()
    calibrated = 1 / (1 + math.exp(-(1.5 * math.log(p / (1 - p)) + 0.25)))
    assert output.data[0]["violence"]["noul"] == pytest.approx(calibrated, abs=1e-12)


@pytest.mark.parametrize(
    ("metadata", "match"),
    [
        (None, "needs a segment"),
        ({"segment": "email"}, "Unknown segment 'email'"),
        ({"segment": ["chat"]}, "Unknown segment"),
        ({"segment": {"chat": 1}}, "Unknown segment"),
    ],
)
def test_missing_or_unknown_segment_is_an_input_error_without_losing_neighbors(scored, monkeypatch, metadata, match):
    adapter, engine = loaded(scored, monkeypatch, none_label=" NONE")
    items = [Item(text="hello", metadata={"segment": "chat"}), Item(text="x", metadata=metadata)]
    output = adapter.extract(items, output_schema={"spam": {"type": "noul"}})
    assert [error and error.code for error in output.errors] == [None, "INVALID_INPUT"]
    assert output.data[0]["spam"]["type"] == "noul"
    assert output.data[1]["spam"]["type"] == "input_error"
    assert output.data[1]["spam"]["code"] == "INVALID_INPUT"
    assert match in output.data[1]["spam"]["message"]
    assert output.data[1]["spam"]["version"] == adapter.version == "policy-2026-12-01"
    assert output.data[1]["spam"]["param"] == "segment"
    assert len(engine.payloads[0]["input_ids"]) == 1


def test_segment_diagnostics_stay_bounded(scored, monkeypatch):
    segments = {f"{index:02d}" + "\U0001f600\x07" * 63: ["spam", "harassment"] for index in range(32)}
    version = "v" + "~" * 127
    (scored.path / "decision_config.json").write_text(json.dumps(SCORING | {"segments": segments, "version": version}))
    adapter, _ = loaded(scored, monkeypatch, none_label=" NONE")
    items = [Item(text="x"), Item(text="x", metadata={"segment": "\U0001f600\x07" * 64})]
    output = adapter.extract(items, output_schema={name: {"type": "noul"} for name in LABELS})
    for data in output.data:
        messages = {answer["message"] for answer in data.values()}
        assert len(messages) == 1
        assert len(json.dumps(messages.pop())) <= label_scoring.MAX_REFUSAL_BYTES
        # Every answer of a fully refused batch at the request's answer bound fits the gateway's 16 MiB read.
        largest = max(len(json.dumps({f"question_{MAX_ANSWERS}": answer})) for answer in data.values())
        assert largest * MAX_ANSWERS < 8 * 1024 * 1024


def test_a_segment_is_refused_by_a_model_without_segments(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch)
    output = adapter.extract([Item(text="x", metadata={"segment": "chat"})], output_schema={"spam": {"type": "noul"}})
    assert output.data[0]["spam"]["type"] == "input_error"
    assert "no segments" in output.data[0]["spam"]["message"]


def test_one_engine_call_per_extract_batch_bounded_by_tokens(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch)
    items = [Item(text=" ".join(["buy"] * (n % 7 + 1))) for n in range(40)]
    adapter.extract(items, output_schema={"spam": {"type": "noul"}})
    assert len(engine.payloads) == 1
    assert len(engine.payloads[0]["input_ids"]) == 40
    adapter._max_forward_tokens = 2 * max(len(ids) for ids in engine.payloads[0]["input_ids"])
    engine.payloads.clear()
    output = adapter.extract(items, output_schema={"spam": {"type": "noul"}})
    assert len(engine.payloads) > 1
    assert sum(len(payload["input_ids"]) for payload in engine.payloads) == 40
    assert output.errors == [None] * 40
    assert [data["spam"]["type"] for data in output.data] == ["noul"] * 40
    assert all(sum(map(len, payload["input_ids"])) <= adapter._max_forward_tokens for payload in engine.payloads)


def test_warmup_scores_every_batch_size_up_to_the_largest_forward(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch, max_concurrent_dispatch=1)
    row = len(checkpoint.tokenizer.encode(TEMPLATE.replace("{text}", "x"), add_special_tokens=False))
    adapter._max_forward_tokens = 5 * row
    adapter.warmup()
    assert [len(payload["input_ids"]) for payload in engine.payloads] == [1, 2, 3, 4, 5]


def test_warmup_ends_with_overlapping_calls_at_the_dispatch_width(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch, max_concurrent_dispatch=3)
    row = len(checkpoint.tokenizer.encode(TEMPLATE.replace("{text}", "x"), add_special_tokens=False))
    adapter._max_forward_tokens = 2 * row
    post = engine.post
    together = threading.Barrier(3, timeout=10)
    overlapping = []

    def record(url, *, json, timeout):
        if len(engine.payloads) >= 2:
            # Each overlap round's calls are all in flight before any is answered.
            overlapping.append(together.wait())
        return post(url, json=json, timeout=timeout)

    monkeypatch.setattr(engine, "post", record)
    adapter.warmup()
    assert [len(payload["input_ids"]) for payload in engine.payloads[:2]] == [1, 2]
    rounds = engine.payloads[2:]
    assert len(rounds) == 3 * label_token.WARMUP_OVERLAP_ROUNDS
    assert len(overlapping) == len(rounds)
    assert all(sum(map(len, payload["input_ids"])) <= adapter._max_forward_tokens for payload in rounds)
    # The overlapping rows vary in length, as traffic's do.
    assert len({len(ids) for payload in rounds for ids in payload["input_ids"]}) > 1


def test_warmup_sends_one_call_at_a_time_without_concurrent_dispatch(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch, max_concurrent_dispatch=1)
    row = len(checkpoint.tokenizer.encode(TEMPLATE.replace("{text}", "x"), add_special_tokens=False))
    adapter._max_forward_tokens = 3 * row
    adapter.warmup()
    assert [len(payload["input_ids"]) for payload in engine.payloads] == [1, 2, 3]


def test_warmup_uses_the_shortest_sample_that_fits(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch, max_concurrent_dispatch=1)
    short = len(checkpoint.tokenizer.encode(TEMPLATE.replace("{text}", "x"), add_special_tokens=False))
    adapter._max_forward_tokens = 2 * short
    adapter.warmup()
    assert [len(payload["input_ids"]) for payload in engine.payloads] == [1, 2]


def test_warmup_skips_a_sample_that_renders_no_row(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch, max_concurrent_dispatch=1)
    row = adapter._row

    def refuse_warm_up(index, text, questions, segment):
        if text == "warm up":
            raise InvalidInputError("The rendered decision prompt is empty")
        return row(index, text, questions, segment)

    monkeypatch.setattr(adapter, "_row", refuse_warm_up)
    # One fitting row of "x" keeps the sweep to one forward.
    adapter._max_forward_tokens = len(
        checkpoint.tokenizer.encode(TEMPLATE.replace("{text}", "x"), add_special_tokens=False)
    )
    adapter.warmup()
    assert [len(payload["input_ids"]) for payload in engine.payloads] == [1]


def test_warmup_sends_only_rows_the_profile_accepts(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch, max_concurrent_dispatch=1)
    short = len(checkpoint.tokenizer.encode(TEMPLATE.replace("{text}", "x"), add_special_tokens=False))
    adapter._max_seq_length = adapter._max_forward_tokens = short
    adapter.warmup()
    assert [len(row) for payload in engine.payloads for row in payload["input_ids"]] == [short]
    engine.payloads.clear()
    adapter._max_seq_length = adapter._max_forward_tokens = short - 1
    adapter.warmup()
    assert engine.payloads == []


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"format_id": "d3-code-readout-v1"}, "format_id"),
        ({"version": ""}, "version id"),
        ({"version": "v" * 129}, "version id"),
        ({"version": 'say "hi"'}, "version id"),
        ({"version": "v\u00e9"}, "version id"),
        ({"threshold": 0.5}, "accepts only"),
        ({"segments": {"chat": ["fraud"]}}, "segment 'chat'"),
        ({"segments": {"chat": []}}, "segment 'chat'"),
        ({"segments": {"c" * 129: ["spam", "harassment"]}}, "1 to 128 characters"),
        ({"segments": {}}, "segments must map"),
        ({"segments": None}, "segments must map"),
        ({"segments": {"\ud800": ["spam", "harassment"]}}, "1 to 128 characters"),
        ({"calibration": {"fraud": {"scale": 1.0}}}, "calibration"),
    ],
)
def test_invalid_scoring_config_fails_the_load(scored, monkeypatch, changes, match):
    (scored.path / "decision_config.json").write_text(json.dumps(SCORING | changes))
    with pytest.raises(ValueError, match=match):
        loaded(scored, monkeypatch, none_label=" NONE")


def test_a_scoring_config_that_is_not_a_file_fails_the_load(scored, monkeypatch):
    (scored.path / "decision_config.json").unlink()
    (scored.path / "decision_config.json").mkdir()
    with pytest.raises(ValueError, match="must be a file"):
        loaded(scored, monkeypatch, none_label=" NONE")


def test_a_broken_scoring_config_link_fails_the_load(scored, monkeypatch):
    (scored.path / "decision_config.json").unlink()
    (scored.path / "decision_config.json").symlink_to(scored.path / "missing.json")
    with pytest.raises(ValueError, match="must be a file"):
        loaded(scored, monkeypatch, none_label=" NONE")


def test_calibration_lives_in_one_place(scored, monkeypatch):
    with pytest.raises(ValueError, match="not both"):
        loaded(scored, monkeypatch, none_label=" NONE", calibration={"spam": {"scale": 2.0}})


def test_an_oversized_input_keeps_its_position_and_its_neighbors(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch)
    adapter._max_seq_length = 8
    output = adapter.extract(
        [Item(text="hello"), Item(text=" ".join(["buy"] * 20)), Item(text="x")],
        output_schema={"spam": {"type": "noul"}, "violence": {"type": "noul"}},
    )
    assert [set(answers) for answers in output.data] == [{"spam", "violence"}] * 3
    assert output.data[1]["violence"] == {
        "type": "input_error",
        "code": "INPUT_TOO_LONG",
        "message": "Decision rows exceed the token budget; no input was truncated",
    }
    assert output.data[0]["spam"]["type"] == output.data[2]["spam"]["type"] == "noul"


def test_a_profile_can_cap_the_engine_prefill_with_a_declared_flag(tmp_path):
    root = Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location("engine_launch_probe", root / "tools/ci/engine_launch_probe.py")
    assert spec is not None
    assert spec.loader is not None
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    profile = {
        "adapter_path": "sie_server.adapters.sglang.label_token:SGLangLabelTokenAdapter",
        "max_batch_tokens": 8192,
        "adapter_options": {
            "loadtime": {
                "prompt_template": TEMPLATE,
                "labels": LABELS,
                "none_label": " NONE",
                "max_forward_tokens": 16384,
                "extra_launch_args": ["--quantization", "fp8", "--max-prefill-tokens", "16384"],
            }
        },
    }
    models = tmp_path / "models"
    models.mkdir()
    config = {
        "sie_id": "acme/policy",
        "hf_id": "acme/policy",
        "tasks": {"extract": {}},
        "max_sequence_length": 2048,
        "profiles": {"default": profile},
    }
    (models / "acme__policy.yaml").write_text(json.dumps(config))
    argv = probe.render_sglang_argv(ModelConfig(**config), models)
    assert argv[argv.index("--max-prefill-tokens") + 1] == "16384"
    bundle = (root / "packages/sie_server/bundles/sglang-cu130.yaml").read_text()
    version = bundle.split("sglang: '==", 1)[1].split("'", 1)[0]
    declared = frozenset((root / f"conformance/engine-flags/sglang-{version}.txt").read_text().split())
    assert probe.undeclared_flags(argv, declared) == []


def test_concurrent_dispatch_is_a_profile_option(checkpoint, monkeypatch):
    assert (
        SGLangLabelTokenAdapter(
            "unused", prompt_template=TEMPLATE, labels=LABELS, none_label=" N"
        ).max_concurrent_dispatch()
        == 64
    )
    adapter, engine = loaded(checkpoint, monkeypatch, none_label=" NONE", max_concurrent_dispatch=16)
    assert adapter.max_concurrent_dispatch() == 16
    assert engine.mounted["http://"]._pool_maxsize == 16
    for value in (0, True, 1.5):
        with pytest.raises(ValueError, match="max_concurrent_dispatch"):
            SGLangLabelTokenAdapter("unused", prompt_template=TEMPLATE, labels=LABELS, max_concurrent_dispatch=value)


@pytest.mark.parametrize("revision", [None, "main"])
def test_the_engine_launches_at_the_commit_the_scoring_config_came_from(scored, tmp_path, monkeypatch, revision):
    snapshot = tmp_path / ("c0ffee" + "0" * 34)
    snapshot.symlink_to(scored.path, target_is_directory=True)
    launched: list[str | None] = []
    original = SGLangLabelTokenAdapter.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._engine = SimpleNamespace(
            server_url="http://localhost:30000",
            _check_loaded=Mock(),
            load=Mock(side_effect=lambda device: launched.append(getattr(self._engine, "_revision", None))),
            unload=Mock(),
        )

    monkeypatch.setattr(SGLangLabelTokenAdapter, "__init__", init)
    adapter = SGLangLabelTokenAdapter(
        "acme/policy-classifier", prompt_template=TEMPLATE, labels=LABELS, none_label=" NONE", revision=revision
    )
    engine = Engine(scored.model)
    monkeypatch.setattr(decision, "resolve_checkpoint", lambda *args, **kwargs: snapshot)
    monkeypatch.setattr(decision.requests, "Session", lambda: engine)
    adapter.load("cuda:0")
    assert adapter.version == "policy-2026-12-01"
    assert launched == [snapshot.name], "the engine starts at the snapshot's commit"


def test_a_local_checkpoint_symlink_launches_the_engine_at_the_directory_the_scoring_config_came_from(
    scored, tmp_path, monkeypatch
):
    link = tmp_path / "current"
    link.symlink_to(scored.path, target_is_directory=True)
    launched: list[str] = []
    original = SGLangLabelTokenAdapter.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._engine = SimpleNamespace(
            server_url="http://localhost:30000",
            _model_name_or_path=self._engine._model_name_or_path,
            _check_loaded=Mock(),
            load=Mock(side_effect=lambda device: launched.append(self._engine._model_name_or_path)),
            unload=Mock(),
        )

    monkeypatch.setattr(SGLangLabelTokenAdapter, "__init__", init)
    adapter = SGLangLabelTokenAdapter(str(link), prompt_template=TEMPLATE, labels=LABELS, none_label=" NONE")
    engine = Engine(scored.model)
    monkeypatch.setattr(decision.requests, "Session", lambda: engine)
    adapter.load("cuda:0")
    assert adapter.version == "policy-2026-12-01"
    assert launched == [str(scored.path.resolve())], "the engine loads the directory the scoring config was read from"


def test_an_engine_response_that_breaks_the_contract_is_a_server_fault(checkpoint, monkeypatch):
    adapter, engine = loaded(checkpoint, monkeypatch)
    monkeypatch.setattr(
        engine,
        "post",
        lambda *args, **kwargs: SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: (_ for _ in ()).throw(ValueError("not JSON"))
        ),
    )
    with pytest.raises(decision.EngineResponseError, match="unreadable"):
        adapter.extract([Item(text="x")], output_schema={"spam": {"type": "noul"}})


@pytest.mark.parametrize("token_id", ["bad", 1.9])
def test_a_malformed_engine_label_entry_is_a_server_fault(checkpoint, monkeypatch, token_id):
    adapter, engine = loaded(checkpoint, monkeypatch)
    row = adapter._row(0, "x", adapter._parse_questions({"spam": {"type": "noul"}}), None)
    response = SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: [{"meta_info": {"prompt_tokens": row.length, "output_token_ids_logprobs": [[[0.0, token_id]]]}}],
    )
    monkeypatch.setattr(engine, "post", lambda *args, **kwargs: response)
    with pytest.raises(decision.EngineResponseError, match=r"malformed decision label entry|non-integer"):
        adapter._label_logprobs([row], [[1]])


def test_a_label_outside_the_segment_is_left_out_of_its_classifications():
    data = [{"0": {"type": "noul", "noul": 0.9}, "1": {"type": "not_applicable"}}]
    rows = classifications(data, ["spam", "violence"], (SimpleNamespace(kind="noul"),))
    assert rows == [[{"label": "spam", "score": 0.9}]]


def test_extract_items_share_batches(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch, max_concurrent_dispatch=32)
    assert adapter.extract_items_share_batches() is True
    assert dispatches_items_alone(adapter) is False


def test_classification_labels_score_the_named_labels_at_their_positions(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch, none_label=" NONE")
    item = [Item(text="you are awful")]
    by_label = adapter.extract(item, labels=["violence", "spam"], options={"multi_label": True})
    named = adapter.extract(
        item, output_schema={"a": {"type": "noul", "name": "violence"}, "b": {"type": "noul", "name": "spam"}}
    )
    assert by_label.classifications == [
        [
            {"label": "violence", "score": named.data[0]["a"]["noul"]},
            {"label": "spam", "score": named.data[0]["b"]["noul"]},
        ]
    ]
    with pytest.raises(InvalidInputError, match="hypothesis_template"):
        adapter.extract(item, labels=["spam"], options={"hypothesis_template": "about {}"})
    with pytest.raises(InvalidInputError, match="multi_label must be a boolean"):
        adapter.extract(item, labels=["spam"], options={"multi_label": None})
    with pytest.raises(InvalidInputError, match="no exclusive choice"):
        adapter.extract(item, labels=["violence", "spam"], options={"multi_label": False})
    assert adapter.extract(item, labels=["spam"], options={"multi_label": False}).classifications
    with pytest.raises(InvalidInputError, match="Unknown question name"):
        adapter.extract(item, labels=["weather"])


def test_a_reload_without_a_scoring_config_drops_the_previous_one(scored, checkpoint, monkeypatch):
    adapter, _ = loaded(scored, monkeypatch, none_label=" NONE")
    assert (adapter.version, adapter._segments is not None) == ("policy-2026-12-01", True)
    adapter._configure(checkpoint.path)
    assert (adapter.version, adapter._segments, adapter._calibration) == (None, None, adapter._yaml_calibration_values)


def test_an_unsegmented_model_scores_a_state_and_ignores_other_metadata(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch, none_label=" NONE")
    schema = {"q": {"type": "noul", "name": "spam"}}
    by_text = adapter.extract([Item(text="hello")], output_schema=schema).data[0]["q"]["noul"]
    by_state = adapter.extract([Item(metadata={"state": "hello"})], output_schema=schema).data[0]["q"]["noul"]
    traced = adapter.extract([Item(text="hello", metadata={"trace_id": "1"})], output_schema=schema).data[0]["q"]
    assert by_state == by_text == traced["noul"]
    refused = adapter.extract([Item(metadata={"state": [{"role": "user", "content": "x"}]})], output_schema=schema)
    assert refused.data[0]["q"]["type"] == "input_error"


def test_text_the_tokenizer_cannot_encode_is_that_inputs_own_refusal(checkpoint, monkeypatch):
    adapter, _ = loaded(checkpoint, monkeypatch, none_label=" NONE")
    schema = {"q": {"type": "noul", "name": "spam"}}
    output = adapter.extract([Item(text="hello"), Item(text="bad \ud800")], output_schema=schema)
    assert output.data[0]["q"]["type"] == "noul"
    assert (output.data[1]["q"]["type"], output.data[1]["q"]["code"]) == ("input_error", "INVALID_INPUT")
