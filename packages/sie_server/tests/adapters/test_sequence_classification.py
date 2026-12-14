"""SequenceClassificationAdapter on tiny random checkpoints, against transformers' text-classification pipeline."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sie_sdk.bundle_utils import match_bundle_models
from sie_server.adapters.sequence_classification import adapter as module
from sie_server.adapters.sequence_classification.adapter import SequenceClassificationAdapter, _chunks
from sie_server.api import decisions, systemone
from sie_server.config.model import AdapterOptions, ExtractTask, ModelConfig, ProfileConfig, Tasks
from sie_server.core.loader import load_adapter
from sie_server.core.registry import ModelRegistry
from sie_server.core.timing import RequestTiming
from sie_server.core.worker import WorkerResult
from sie_server.types.inputs import InvalidInputError, Item
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    AutoTokenizer,
    BertConfig,
    BertForSequenceClassification,
    BertTokenizerFast,
    GPT2Config,
    GPT2ForSequenceClassification,
    PreTrainedTokenizerFast,
    XLNetConfig,
    XLNetForSequenceClassification,
    XLNetTokenizerFast,
    pipeline,
)

ADAPTER_PATH = "sie_server.adapters.sequence_classification.adapter:SequenceClassificationAdapter"
DEFAULT_BUNDLE = Path(__file__).resolve().parents[2] / "bundles" / "default.yaml"
WORDS = ["good", "bad", "stock", "price", "rose", "fell", "the", "a", "market", "today", "very", "not", "."]
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]
WINDOW = 16
TEXTS = ["the stock price rose today .", "the market fell very bad", "good", "", "not good not bad " * 20]
SPECIAL = ["<pad>", "<unk>", "<sep>", "<cls>", "<mask>", "<s>", "</s>", "<eop>", "<eod>"]


def _checkpoint(root: Path, labels: list[str], *, problem_type: str | None = None, seed: int = 0) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab = root / "vocab.txt"
    vocab.write_text("\n".join(VOCAB) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True, model_max_length=WINDOW)
    sizes = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64}
    config = BertConfig(vocab_size=len(VOCAB), max_position_embeddings=64, problem_type=problem_type, **sizes)
    config.id2label, config.label2id = dict(enumerate(labels)), {label: i for i, label in enumerate(labels)}
    torch.manual_seed(seed)
    model = BertForSequenceClassification(config).eval()
    with torch.no_grad():
        model.classifier.weight.normal_(0.0, 2.0)
    model.save_pretrained(root)
    tokenizer.save_pretrained(root)
    return root


def _word_checkpoint(root: Path, kind: str, *, pad: str | None = "<pad>", pad_id: int | None = None) -> Path:
    """XLNet pads left and reads segment ids. GPT-2 adds no special tokens and reads the last real token."""
    backend = Tokenizer(models.WordLevel({token: i for i, token in enumerate([*SPECIAL, *WORDS])}, unk_token="<unk>"))  # noqa: S106
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    labels = {"id2label": {0: "yes", 1: "no"}, "label2id": {"yes": 0, "no": 1}, "vocab_size": len(SPECIAL) + len(WORDS)}
    torch.manual_seed(2)
    if kind == "xlnet":
        backend.post_processor = processors.TemplateProcessing(
            single="$A:0 <sep>:0 <cls>:2", special_tokens=[("<sep>", 2), ("<cls>", 3)]
        )
        tokenizer = XLNetTokenizerFast(tokenizer_object=backend)
        config = XLNetConfig(
            d_model=32, n_layer=2, n_head=2, d_inner=64, pad_token_id=0, initializer_range=0.1, **labels
        )
        model, head = XLNetForSequenceClassification(config), "logits_proj"
    else:
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", pad_token=pad)  # noqa: S106
        config = GPT2Config(n_embd=32, n_layer=2, n_head=2, n_positions=64, pad_token_id=pad_id, **labels)
        model, head = GPT2ForSequenceClassification(config), "score"
    with torch.no_grad():
        getattr(model, head).weight.normal_(0.0, 2.0)
    model.eval().save_pretrained(root)
    tokenizer.save_pretrained(root)
    return root


@pytest.fixture(scope="module")
def single(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _checkpoint(tmp_path_factory.mktemp("single"), ["positive", "negative", "neutral"])


@pytest.fixture(scope="module")
def multi(tmp_path_factory: pytest.TempPathFactory) -> Path:
    labels = ["toxic", "insult", "threat", "obscene"]
    return _checkpoint(tmp_path_factory.mktemp("multi"), labels, problem_type="multi_label_classification", seed=1)


@pytest.fixture(scope="module")
def xlnet(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _word_checkpoint(tmp_path_factory.mktemp("xlnet"), "xlnet")


@pytest.fixture(scope="module")
def gpt2(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _word_checkpoint(tmp_path_factory.mktemp("gpt2"), "gpt2")


def _adapter(path: Path, **kwargs) -> SequenceClassificationAdapter:
    adapter = SequenceClassificationAdapter(path, max_seq_length=kwargs.pop("max_seq_length", WINDOW), **kwargs)
    adapter.load("cpu")
    return adapter


def _reference(path: Path, texts: list[str]) -> list[dict[str, float]]:
    pipe = pipeline("text-classification", model=str(path), device="cpu")
    rows = pipe(texts, top_k=None, truncation=True, max_length=WINDOW)
    return [{entry["label"]: entry["score"] for entry in row} for row in rows]


def _scores(output, i: int) -> dict[str, float]:
    return {entry["label"]: entry["score"] for entry in output.classifications[i]}


@pytest.mark.parametrize("fixture", ["single", "multi", "xlnet", "gpt2"])
def test_scores_match_the_text_classification_pipeline(fixture: str, request: pytest.FixtureRequest) -> None:
    path = request.getfixturevalue(fixture)
    texts = [text for text in TEXTS if text or fixture != "gpt2"]  # GPT-2 encodes "" to no tokens.
    output = _adapter(path).extract([Item(text=text) for text in texts])
    tokenizer = AutoTokenizer.from_pretrained(path)
    for i, expected in enumerate(_reference(path, texts)):
        actual = _scores(output, i)
        assert actual.keys() == expected.keys()
        for label, score in expected.items():
            assert actual[label] == pytest.approx(score, abs=1e-6)
        ranked = [entry["score"] for entry in output.classifications[i]]
        assert ranked == sorted(ranked, reverse=True)
    assert output.input_token_counts == [
        len(tokenizer(text, truncation=True, max_length=WINDOW)["input_ids"]) for text in texts
    ]
    assert output.errors is None
    assert output.entities == [[] for _ in texts]


def test_a_text_without_tokens_fails_alone(gpt2: Path) -> None:
    output = _adapter(gpt2).extract([Item(text=""), Item(text="good")])
    assert output.errors is not None
    assert [error and error.code for error in output.errors] == ["INVALID_INPUT", None]
    assert [len(row) for row in output.classifications] == [0, 2]
    assert output.input_token_counts == [0, 1]


def test_padding_ids_that_disagree_or_are_missing_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"pads with id 0 but config\.pad_token_id is 1"):
        _adapter(_word_checkpoint(tmp_path / "differ", "gpt2", pad_id=1))
    with pytest.raises(ValueError, match=r"Neither the tokenizer nor config\.pad_token_id"):
        _adapter(_word_checkpoint(tmp_path / "none", "gpt2", pad=None))


def test_one_class_head_is_always_a_sigmoid(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "one", ["relevant"])
    score = _adapter(path).extract([Item(text="good stock")]).classifications[0][0]["score"]
    assert 0.0 < score < 1.0
    assert score == pytest.approx(_reference(path, ["good stock"])[0]["relevant"], abs=1e-6)


def test_regression_heads_and_duplicate_names_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Regression"):
        _adapter(_checkpoint(tmp_path / "reg", ["score"], problem_type="regression"))
    with pytest.raises(ValueError, match="unique"):
        _adapter(_checkpoint(tmp_path / "dup", ["same", "same"]))


def test_labels_select_classes_without_renormalizing(single: Path) -> None:
    adapter = _adapter(single)
    items = [Item(text="the price rose")]
    full = _scores(adapter.extract(items), 0)
    subset = adapter.extract(items, labels=["neutral", "positive"])
    assert {entry["label"] for entry in subset.classifications[0]} == {"neutral", "positive"}
    for entry in subset.classifications[0]:
        assert entry["score"] == full[entry["label"]]


@pytest.mark.parametrize(
    ("labels", "match"),
    [
        (["bullish"], "not one of this model's classes"),
        (["positive", "positive"], "unique"),
        ([], "non-empty"),
        ([7], "not one of this model's classes"),
        (["x" * 10_000], "^.{0,400}$"),
    ],
)
def test_invalid_labels_are_refused_with_a_bounded_message(single: Path, labels: list, match: str) -> None:
    with pytest.raises(InvalidInputError, match=match):
        _adapter(single).extract([Item(text="good")], labels=labels)


@pytest.mark.parametrize("options", [{"top_k": 1}, {"multi_label": True}, {"overflow_policy": "drop"}])
def test_invalid_options_are_refused(single: Path, options: dict) -> None:
    with pytest.raises(InvalidInputError):
        _adapter(single).extract([Item(text="good")], options=options)


@pytest.mark.parametrize(
    ("request_field", "match"),
    [
        ({"instruction": "Classify."}, "no instruction"),
        ({"labels": ["positive"], "output_schema": {"positive": {"type": "noul"}}}, "either labels or output_schema"),
        ({"output_schema": {"type": "object"}}, "type, name, instructions and criteria"),
        ({"output_schema": {}}, "1 to 1000"),
        ({"output_schema": {"q": {"type": "noul", "name": "positive", "extra": 1}}}, "type, name, instructions"),
        ({"output_schema": {"q": {"type": "choice", "name": "positive"}}}, "predicate questions only"),
        ({"output_schema": {"q": {"type": "noul", "name": "positive", "criteria": ["a"]}}}, "predicate questions only"),
        ({"output_schema": {"q": {"type": "noul", "name": "bullish"}}}, "Question name 'bullish' is not one"),
        ({"output_schema": {"bullish": {"type": "noul"}}}, "Question name 'bullish' is not one"),
    ],
)
def test_invalid_requests_are_refused(single: Path, request_field: dict, match: str) -> None:
    with pytest.raises(InvalidInputError, match=match):
        _adapter(single).extract([Item(text="good")], **request_field)


@pytest.mark.parametrize("fixture", ["single", "multi"])
def test_predicate_questions_are_answered_with_their_class_scores(fixture: str, request: pytest.FixtureRequest) -> None:
    adapter = _adapter(request.getfixturevalue(fixture))
    items = [Item(text=text) for text in TEXTS]
    scores = [_scores(adapter.extract(items), i) for i in range(len(items))]
    names = list(scores[0])
    schema = {
        "first": {"type": "noul", "name": names[0], "instructions": "not read"},
        names[1]: {"type": "noul"},
        "again": {"type": "noul", "name": names[0]},
    }
    output = adapter.extract(items, output_schema=schema, options={"overflow_policy": "truncate_text"})
    assert output.classifications is None
    assert output.data is not None
    for answers, expected in zip(output.data, scores, strict=True):
        assert list(answers) == ["first", names[1], "again"]
        top = max(expected, key=lambda name: expected[name])
        for qid, name in zip(answers, [names[0], names[1], names[0]], strict=True):
            p = expected[name]
            answer = p > 0.5 if fixture == "multi" else name == top
            assert answers[qid] == {"type": "noul", "noul": p, "answer": answer, "confidence": max(p, 1.0 - p)}


def test_a_softmax_head_answers_true_for_its_most_probable_class_only(single: Path, multi: Path) -> None:
    softmax = _adapter(single)
    # The top class is below 0.5, and a tie goes to the lower index.
    assert [softmax._predicate([0.4, 0.35, 0.25], i)["answer"] for i in range(3)] == [True, False, False]
    assert [softmax._predicate([0.2, 0.4, 0.4], i)["answer"] for i in range(3)] == [False, True, False]
    sigmoid = _adapter(multi)
    assert [sigmoid._predicate([0.9, 0.6, 0.5, 0.1], i)["answer"] for i in range(4)] == [True, True, False, False]


def test_a_quoted_value_is_bounded_before_its_repr_is_built() -> None:
    with patch.object(module, "repr", side_effect=AssertionError("unbounded repr"), create=True):
        assert len(module._quoted(["x" * 100_000] * 1000)) <= 64
        assert len(module._quoted("x" * 100_000)) <= 64


def test_an_unreadable_item_fails_alone_on_the_question_path(single: Path) -> None:
    over = " ".join(["good"] * WINDOW)
    items = [Item(text="good"), Item(text=over), Item(), Item(text="bad", metadata={"segment": "chat"})]
    schema = {"q": {"type": "noul", "name": "positive"}}
    output = _adapter(single).extract(items, output_schema=schema, options={"overflow_policy": "error"})
    assert output.errors is not None
    assert [error and error.code for error in output.errors] == [
        None,
        "INPUT_TOO_LONG",
        "INVALID_INPUT",
        "INVALID_INPUT",
    ]
    assert output.data is not None
    assert output.data[0]["q"]["type"] == "noul"
    assert output.data[1:3] == [{}, {}]
    refusal = {"type": "input_error", "code": "INVALID_INPUT", "message": "This model has no segments; omit segment"}
    assert output.data[3] == {"q": refusal | {"param": "segment"}}
    assert output.input_token_counts == [3, 0, 0, 0]


def test_profile_labels_must_copy_the_checkpoint_classes(single: Path) -> None:
    # Any order: the profile's order is the order of the questions.
    assert _adapter(single, labels={"neutral": 2, "positive": 0, "negative": 1})._labels == (
        "positive",
        "negative",
        "neutral",
    )
    for labels in (
        {"positive": 0, "negative": 2, "neutral": 1},
        {"positive": 0, "negative": 1},
        {"positive": 0, "negative": 1, "neutral": 2, "mixed": 3},
    ):
        with pytest.raises(ValueError, match=r"labels must map every class of the checkpoint's config\.id2label"):
            _adapter(single, labels=labels)
    for labels in ({}, ["positive"], {"positive": True}, {"positive": "0"}, {"": 0}):
        with pytest.raises(ValueError, match="labels must map class names to their integer indices"):
            SequenceClassificationAdapter(single, labels=labels)
    # YAML reads an unquoted yes or no as a boolean.
    with pytest.raises(ValueError, match=r"string\. Quote a name such as yes, no"):
        SequenceClassificationAdapter(single, labels={True: 0, False: 1})


def test_long_text_is_truncated_like_the_pipeline(single: Path) -> None:
    adapter = _adapter(single)
    text = "the stock price rose today and the market fell " * 40
    output = adapter.extract([Item(text=text)], options={"overflow_policy": "truncate_text"})
    assert output.input_token_counts == [WINDOW]
    expected = _reference(single, [text])[0]
    for label, score in _scores(output, 0).items():
        assert score == pytest.approx(expected[label], abs=1e-6)
    assert adapter.extract([Item(text=text)]).classifications == output.classifications


def test_an_item_too_long_or_without_text_fails_alone(single: Path) -> None:
    fits = "the stock price rose today ."  # 6 words + 2 special tokens
    exact, over = " ".join(["good"] * (WINDOW - 2)), " ".join(["good"] * (WINDOW - 1))
    items = [Item(text=fits), Item(text=over), Item(text=exact), Item()]
    output = _adapter(single).extract(items, options={"overflow_policy": "error"})
    assert output.errors is not None
    assert [error and error.code for error in output.errors] == [None, "INPUT_TOO_LONG", None, "INVALID_INPUT"]
    assert [len(row) for row in output.classifications] == [3, 0, 3, 0]
    assert output.input_token_counts == [8, 0, WINDOW, 0]
    assert _adapter(single).extract([Item()]).classifications == [[]]


def test_forward_chunks_do_not_change_scores(single: Path) -> None:
    items = [Item(text=text) for text in TEXTS * 3]
    whole = _adapter(single, max_forward_tokens=1 << 20).extract(items)
    chunked = _adapter(single, max_forward_tokens=WINDOW).extract(items)
    for a, b in zip(whole.classifications, chunked.classifications, strict=True):
        assert [entry["label"] for entry in a] == [entry["label"] for entry in b]
        for x, y in zip(a, b, strict=True):
            assert x["score"] == pytest.approx(y["score"], abs=1e-5)
    assert whole.input_token_counts == chunked.input_token_counts


def test_forward_passes_stay_within_budget() -> None:
    assert _chunks([512] * 64, 16384) == [(0, 32), (32, 32)]
    assert _chunks([512, 20, 20], 1024) == [(0, 2), (2, 1)]
    with pytest.raises(ValueError, match="exceeds the 100-token forward budget"):
        _chunks([600, 600], 100)
    assert _chunks([], 16384) == []


def test_window_is_clamped_to_the_checkpoint(single: Path) -> None:
    assert _adapter(single, max_seq_length=10_000)._max_length == WINDOW
    assert _adapter(single, max_seq_length=8)._max_length == 8
    assert _adapter(single, max_seq_length=None)._max_length == WINDOW
    with pytest.raises(ValueError, match="max_seq_length"):
        SequenceClassificationAdapter(single, max_seq_length=1)
    with pytest.raises(ValueError, match="max_forward_tokens"):
        SequenceClassificationAdapter(single, max_forward_tokens=0)
    with pytest.raises(ValueError, match=f"max_forward_tokens must be at least the {WINDOW}-token window"):
        _adapter(single, max_forward_tokens=WINDOW - 1)


def test_capacity_reads_the_tokenizer_and_the_position_table() -> None:
    capacity, unset = SequenceClassificationAdapter._capacity, SimpleNamespace(model_max_length=int(1e30))
    roberta = SimpleNamespace(model_type="roberta", max_position_embeddings=514, pad_token_id=1)
    assert capacity(unset, roberta) == 512
    assert capacity(SimpleNamespace(model_max_length=128), roberta) == 128
    assert capacity(unset, SimpleNamespace(model_type="bert", max_position_embeddings=512)) == 512
    assert capacity(unset, SimpleNamespace(model_type="custom")) > 1 << 30


def test_metering_fallback_counts_the_clamped_window(single: Path) -> None:
    adapter = _adapter(single, max_seq_length=10_000)
    items = [Item(text="good " * 100), Item(text="bad")]
    assert adapter.count_input_tokens(items) == adapter.extract(items).input_token_counts == [WINDOW, 3]


def test_extract_requires_a_loaded_model(single: Path) -> None:
    adapter = SequenceClassificationAdapter(single, max_seq_length=WINDOW)
    with pytest.raises(RuntimeError):
        adapter.extract([Item(text="good")])
    adapter.load("cpu")
    adapter.unload()
    with pytest.raises(RuntimeError):
        adapter.extract([Item(text="good")])


def test_load_installs_the_transformers_guard_before_reading_the_checkpoint(single: Path) -> None:
    with (
        patch.object(module, "install_transformers_security_fixes", side_effect=RuntimeError("guard")),
        patch("transformers.AutoConfig.from_pretrained") as read_config,
        pytest.raises(RuntimeError, match="guard"),
    ):
        _adapter(single)
    read_config.assert_not_called()


def test_a_weights_path_config_loads_through_the_default_bundle(single: Path, tmp_path: Path) -> None:
    loadtime = {"labels": {"positive": 0, "negative": 1, "neutral": 2}}
    profile = ProfileConfig(
        adapter_path=ADAPTER_PATH, max_batch_tokens=4096, adapter_options=AdapterOptions(loadtime=loadtime)
    )
    config = ModelConfig(
        sie_id="acme/tuned-classifier",
        weights_path=single,
        tasks=Tasks(extract=ExtractTask()),
        profiles={"default": profile},
        max_sequence_length=WINDOW,
    )
    adapter = load_adapter(config, tmp_path, device="cpu")
    assert isinstance(adapter, SequenceClassificationAdapter)
    adapter.load("cpu")
    labels = {entry["label"] for entry in adapter.extract([Item(text="good")]).classifications[0]}
    assert labels == {"positive", "negative", "neutral"}
    models = tmp_path / "models"
    models.mkdir()
    entry = {"sie_id": "acme/tuned-classifier", "profiles": {"default": {"adapter_path": ADAPTER_PATH}}}
    (models / "acme__tuned-classifier.yaml").write_text(yaml.safe_dump(entry))
    assert match_bundle_models(DEFAULT_BUNDLE, models) == ["acme/tuned-classifier"]


def test_a_tuned_classifier_answers_on_the_decision_routes(single: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter(single, labels={"negative": 1, "positive": 0, "neutral": 2})
    loadtime = {"labels": {"negative": 1, "positive": 0, "neutral": 2}}
    profile = ProfileConfig(
        adapter_path=ADAPTER_PATH, max_batch_tokens=4096, adapter_options=AdapterOptions(loadtime=loadtime)
    )
    config = ModelConfig(
        sie_id="acme/tuned-classifier",
        weights_path=single,
        tasks=Tasks(extract=ExtractTask()),
        profiles={"default": profile},
    )
    registry = MagicMock(spec=ModelRegistry)
    registry.has_model.return_value = True
    registry.get_config.return_value = config

    async def worker(_registry, _key, items, *, output_schema, options):
        output = adapter.extract(items, output_schema=output_schema, options=options)
        return WorkerResult(output=output, timing=RequestTiming())

    route = SimpleNamespace(key="route", headers=dict)
    monkeypatch.setattr(systemone, "route_request", AsyncMock(return_value=route))
    monkeypatch.setattr(systemone, "_extract_via_worker", worker)
    app = FastAPI()
    app.include_router(decisions.router)
    app.include_router(systemone.router)
    app.state.registry = registry
    client = TestClient(app)
    text = "the stock price rose today ."
    expected = _scores(adapter.extract([Item(text=text)]), 0)

    response = client.post("/v1/decisions", json={"model": "acme/tuned-classifier", "input": text})
    assert response.status_code == 200, response.text
    answers = response.json()["answers"]
    assert [answer["name"] for answer in answers] == ["negative", "positive", "neutral"]
    for answer in answers:
        assert answer["type"] == "predicate"
        assert answer["probability"] == pytest.approx(expected[answer["name"]])
    assert response.json()["usage"]["input_tokens"] == 8

    question = {"type": "predicate", "name": "positive", "instructions": "Is it positive?"}
    batch = {
        "model": "acme/tuned-classifier",
        "inputs": [{"input": text}, {"input": "x " * 40}],
        "questions": [question],
    }
    results = client.post("/v1/decisions", json=batch).json()["results"]
    assert results[0]["answers"][0]["probability"] == pytest.approx(expected["positive"])
    assert results[1]["error"]["code"] == "INPUT_TOO_LONG"

    unknown = client.post("/v1/decisions", json={**batch, "questions": [{"type": "predicate", "name": "bullish"}]})
    assert (unknown.status_code, unknown.json()["error"]["param"]) == (400, "questions[0].name")

    native = client.post(
        "/v1/systemone",
        json={"model": "acme/tuned-classifier", "state": text, "questions": {"positive": {"type": "noul"}}},
    )
    assert native.status_code == 200, native.text
    assert native.json()["answers"]["positive"]["noul"] == pytest.approx(expected["positive"])
