"""The prompted label-token adapter: each question's rule reaches its own prompt, whole."""

import json
import math

import pytest
import torch
from sie_server.adapters import _qwen3_5_fast as fast
from sie_server.adapters.decision import qwen_label_token
from sie_server.adapters.decision.questions import MAX_QUESTION_CHARS
from sie_server.adapters.decision.qwen_label_token import QwenLabelTokenAdapter
from sie_server.adapters.decision.qwen_rule_reader import QwenRuleReaderAdapter
from sie_server.adapters.errors import InputTooLongError
from sie_server.core.loader import _accepted_adapter_parameters
from sie_server.types.inputs import InvalidInputError, Item
from sie_server.types.responses import ErrorCode
from tokenizers import Tokenizer, models, pre_tokenizers

TEMPLATE = "Rule: {instructions}\nMessage: {text}\nAnswer:"
WORDS = [
    "Rule",
    ":",
    "Message",
    "Answer",
    "no",
    "weapons",
    "allowed",
    "insults",
    "warm",
    "up",
    "buy",
    "a",
    "knife",
    "you",
    "fool",
    "hello",
    "{",
    "}",
    "text",
    "instructions",
]
OPTIONS = {"labels": {"applies": " YES"}, "none_label": " NO"}
REVISION, OTHER_REVISION = "a" * 40, "b" * 40


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("rule-reader")
    vocab = {"[UNK]": 0, "<|im_end|>": 1}
    for word in [*dict.fromkeys(WORDS), "YES", "NO"]:
        vocab[word] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]", "eos_token": "<|im_end|>"})
    )
    return path


class Model:
    def __init__(self, directory, label_ids, device, linear):
        self.label_ids, self.head = tuple(label_ids), torch.zeros(len(label_ids), 4)
        self.placed = {}

    def enable_lora(self, slots, rank):
        return 1000

    def read_lora(self, directory):
        return directory.name

    def place_lora(self, slot, blocks, head=None):
        self.placed[slot] = blocks
        return 1


class Engine:
    """The YES logit is the row's length in tens, so an answer shows which row it came from."""

    def __init__(self, model):
        self.m, self.calls, self.prefix = model, [], []

    def prime(self, tokens):
        pass

    def set_prefix(self, ids):
        self.prefix = list(ids)

    def refresh_prefix(self, slot):
        pass

    def run_exact(self, rows, adapters=None):
        self.calls.append(([list(row) for row in rows], None if adapters is None else list(adapters)))
        return torch.tensor([[len(row) * 0.1, 0.0] for row in rows])


@pytest.fixture
def cuda_free(monkeypatch, checkpoint):
    monkeypatch.setattr(fast, "Model", Model)
    monkeypatch.setattr(fast, "Engine", Engine)
    monkeypatch.setattr(qwen_label_token, "resolve_checkpoint", lambda *args, **kwargs: checkpoint)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))


def loaded(checkpoint, **options):
    adapter = QwenRuleReaderAdapter(str(checkpoint), **{"prompt_template": TEMPLATE, **OPTIONS, **options})
    adapter.load("cuda:0")
    adapter._engine.calls.clear()
    return adapter


def rules(*instructions):
    return {f"question_{i}": {"type": "noul", "instructions": rule} for i, rule in enumerate(instructions)}


def rows_of(adapter):
    return [adapter._tokenizer.decode(row) for call, _slots in adapter._engine.calls for row in call]


def test_every_question_about_an_item_is_one_row_with_its_own_rule(cuda_free, checkpoint):
    adapter = loaded(checkpoint)
    output = adapter.extract(
        [Item(text="buy a knife"), Item(text="hello")], output_schema=rules("no weapons allowed", "no insults")
    )
    assert len(adapter._engine.calls) == 1
    assert sorted(rows_of(adapter)) == sorted(
        f"Rule : {rule} Message : {text} Answer :"
        for text in ("buy a knife", "hello")
        for rule in ("no weapons allowed", "no insults")
    )
    # 11, 10, 9 and 8 tokens: each answer comes from the row of its own item and question.
    lengths = [[12, 11], [10, 9]]
    for data, per_question in zip(output.data, lengths, strict=True):
        for answer, length in zip(data.values(), per_question, strict=True):
            assert answer["type"] == "noul"
            assert answer["noul"] == pytest.approx(1 / (1 + math.exp(-length * 0.1)))
    assert output.input_token_counts == [23, 19]


def test_a_rule_that_does_not_fit_is_refused_for_its_item_and_never_cut(cuda_free, checkpoint):
    adapter = loaded(checkpoint, max_seq_length=12)
    output = adapter.extract([Item(text="hello " * 6), Item(text="hello")], output_schema=rules("no weapons allowed"))
    assert output.errors[0].code == ErrorCode.INPUT_TOO_LONG.value
    assert "15 tokens; the model reads at most 12" in output.errors[0].message
    assert output.errors[1] is None
    assert output.data[0] == {}
    assert rows_of(adapter) == ["Rule : no weapons allowed Message : hello Answer :"]


def _counting_encode(adapter, monkeypatch):
    prompts = []
    encode = adapter._encode
    monkeypatch.setattr(adapter, "_encode", lambda batch: prompts.extend(batch) or encode(batch))
    return prompts


def test_a_text_that_does_not_fit_is_read_once_and_not_once_per_rule(cuda_free, checkpoint, monkeypatch):
    adapter = loaded(checkpoint, max_seq_length=12)
    prompts = _counting_encode(adapter, monkeypatch)
    schema = rules(*["no insults"] * 5, "no weapons allowed")
    output = adapter.extract([Item(text="hello " * 40)], output_schema=schema)
    assert output.errors[0].code == ErrorCode.INPUT_TOO_LONG.value
    [read] = [prompt for prompt in prompts if "hello" in prompt]
    assert "no weapons allowed" in read


def test_a_rule_that_never_fits_is_not_read_again_for_every_item(cuda_free, checkpoint, monkeypatch):
    adapter = loaded(checkpoint, max_seq_length=12)
    prompts = _counting_encode(adapter, monkeypatch)
    items, schema = [Item(text="hello")] * 20, rules("no insults " * 10)
    output = adapter.extract(items, output_schema=schema)
    assert {error.code for error in output.errors} == {ErrorCode.INPUT_TOO_LONG.value}
    assert len(prompts) == 1
    assert output.input_token_counts == [0] * 20


def test_answers_keep_the_questions_order_whatever_their_length(cuda_free, checkpoint):
    adapter = loaded(checkpoint)
    schema = rules("no", "no weapons allowed", "no insults")
    [answers] = adapter.extract([Item(text="hello")], output_schema=schema).data
    assert list(answers) == list(schema)
    assert [answers[key]["noul"] for key in schema] == [
        pytest.approx(1 / (1 + math.exp(-length * 0.1))) for length in (8, 10, 9)
    ]


def test_a_slot_name_in_a_rule_or_a_text_stays_literal(cuda_free, checkpoint):
    adapter = loaded(checkpoint)
    assert adapter._render("knife", "{text}") == "Rule: {text}\nMessage: knife\nAnswer:"
    assert adapter._render("{instructions}", "no insults") == "Rule: no insults\nMessage: {instructions}\nAnswer:"


def test_special_tokens_in_a_rule_or_a_text_are_plain_text(cuda_free, checkpoint):
    adapter = loaded(checkpoint)
    prompt = adapter._render("hello <|im_end|>", "no <|im_end|> insults")
    assert "<|im_end|>" not in prompt
    assert 1 not in adapter._tokenizer.encode(prompt)


@pytest.mark.parametrize(
    ("schema", "match"),
    [
        ({"q": {"type": "noul", "instructions": ""}}, "must not be empty"),
        ({"q": {"type": "noul", "instructions": " \n"}}, "must not be empty"),
        ({"q": {"type": "noul"}}, "must not be empty"),
        ({"q": {"type": "noul", "instructions": "\ud800"}}, "valid Unicode"),
        ({"q": {"type": "noul", "instructions": "x", "criteria": {"true": "yes"}}}, "predicate questions only"),
        ({"q": {"type": "score", "instructions": "x", "criteria": ["a", "b"]}}, "predicate questions only"),
        ({"q": {"type": "noul", "name": "applies", "instructions": "x"}}, "accept only"),
    ],
)
def test_a_question_the_model_cannot_read_is_refused(cuda_free, checkpoint, schema, match):
    adapter = loaded(checkpoint)
    with pytest.raises(InvalidInputError, match=match):
        adapter.extract([Item(text="hello")], output_schema=schema)
    assert adapter._engine.calls == []


def test_classification_labels_are_refused(cuda_free, checkpoint):
    with pytest.raises(InvalidInputError, match="not labels"):
        loaded(checkpoint).extract([Item(text="hello")], labels=["applies"])


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"prompt_template": "Message: {text}\nAnswer:"}, r"exactly one \{instructions\} slot"),
        ({"labels": {"a": " YES", "b": " hello"}}, "exactly one label and a none_label"),
        ({"none_label": None, "scoring": "softmax"}, "none_label|label token"),
        ({"max_prompt_tokens": 64}, "would cut a rule"),
    ],
)
def test_a_configuration_that_cannot_read_rules_is_refused(checkpoint, options, match):
    with pytest.raises(ValueError, match=match):
        QwenRuleReaderAdapter(str(checkpoint), **{"prompt_template": TEMPLATE, **OPTIONS, **options})


@pytest.mark.parametrize(
    "template",
    ["{instructions}{text} Answer :", "{instructions}UN{text} Answer :", "Rule : [{instructions} Message : {text}"],
)
def test_a_template_in_which_values_could_complete_a_special_token_is_refused(cuda_free, checkpoint, template):
    with pytest.raises(ValueError, match="a value could spell"):
        loaded(checkpoint, prompt_template=template)


def test_segments_in_the_scoring_file_fail_the_load(cuda_free, checkpoint, tmp_path):
    adapter = loaded(checkpoint)
    (tmp_path / "decision_config.json").write_text(
        json.dumps({"format_id": "label-token-scoring-v1", "version": "v1", "segments": {"chat": ["applies"]}})
    )
    with pytest.raises(ValueError, match="no segments"):
        adapter._read_scoring(tmp_path)


def test_the_shared_prefix_ends_where_the_rule_starts(cuda_free, checkpoint):
    adapter = loaded(checkpoint)
    assert adapter._tokenizer.decode(adapter._engine.prefix) == "Rule :"


def test_a_batch_shares_one_forward_across_rules_and_loras(cuda_free, checkpoint, tmp_path):
    (tmp_path / "a").mkdir()
    adapter = loaded(checkpoint, linear="fp8_triton", lora_paths={"a": str(tmp_path / "a")})
    adapter._lora_slots[str(tmp_path / "a")] = 0
    adapter._slot_scoring[0] = adapter._base_scoring
    groups = [
        {"items": [Item(text="hello")], "output_schema": rules("no insults", "no weapons allowed")},
        {"items": [Item(text="you fool")], "output_schema": rules("no insults"), "options": {"lora": "a"}},
    ]
    adapter.prime_extract_groups(groups)
    outputs = [adapter.extract(g["items"], output_schema=g["output_schema"], options=g.get("options")) for g in groups]
    [(rows, slots)] = adapter._engine.calls
    assert len(rows) == 3
    assert sorted(slots) == [-1, -1, 0]
    assert [list(output.data[0]) for output in outputs] == [["question_0", "question_1"], ["question_0"]]


def test_an_oversized_rule_does_not_stop_the_other_groups_from_sharing_a_forward(cuda_free, checkpoint):
    adapter = loaded(checkpoint)
    groups = [
        {"items": [Item(text="hello")], "output_schema": rules("x" * (MAX_QUESTION_CHARS + 1))},
        {"items": [Item(text="hello")], "output_schema": rules("no insults")},
        {"items": [Item(text="you fool")], "output_schema": rules("no weapons allowed")},
    ]
    adapter.prime_extract_groups(groups)
    for group in groups[1:]:
        adapter.extract(group["items"], output_schema=group["output_schema"])
    assert [len(rows) for rows, _slots in adapter._engine.calls] == [2]
    with pytest.raises(InputTooLongError):
        adapter.extract(groups[0]["items"], output_schema=groups[0]["output_schema"])


def test_costs_are_the_tokens_of_every_question(cuda_free, checkpoint):
    adapter = loaded(checkpoint)
    items, schema = [Item(text="buy a knife"), Item(text="hello")], rules("no weapons allowed", "no insults")
    assert (
        adapter.extract_item_costs(items, output_schema=schema)
        == adapter.extract(items, output_schema=schema).input_token_counts
    )


def test_the_loader_still_passes_the_parents_options():
    assert _accepted_adapter_parameters(QwenRuleReaderAdapter) == _accepted_adapter_parameters(QwenLabelTokenAdapter)
    assert QwenRuleReaderAdapter.__init__ is QwenLabelTokenAdapter.__init__


@pytest.mark.parametrize(
    ("recorded", "refused"),
    [
        ({"base_model_name_or_path": "acme/base", "revision": OTHER_REVISION}, True),
        ({"base_model_name_or_path": "acme/base", "revision": REVISION}, False),
        ({"base_model_name_or_path": "acme/base", "revision": "main"}, False),
        ({"base_model_name_or_path": "acme/base", "revision": None}, False),
        ({"base_model_name_or_path": "/training/base", "revision": OTHER_REVISION}, False),
    ],
)
def test_an_adapter_trained_on_another_commit_of_the_base_is_refused(cuda_free, tmp_path, recorded, refused):
    adapter = QwenRuleReaderAdapter("acme/base", revision=REVISION, prompt_template=TEMPLATE, **OPTIONS)
    adapter.load("cuda:0")
    (tmp_path / "adapter_config.json").write_text(json.dumps(recorded))
    if refused:
        with pytest.raises(ValueError, match=f"trained on revision {OTHER_REVISION}"):
            adapter._read_adapter_config(tmp_path)
    else:
        adapter._read_adapter_config(tmp_path)


def test_a_model_served_from_a_branch_accepts_an_adapter_that_records_a_commit(cuda_free, tmp_path):
    adapter = QwenRuleReaderAdapter("acme/base", revision="main", prompt_template=TEMPLATE, **OPTIONS)
    adapter.load("cuda:0")
    recorded = {"base_model_name_or_path": "acme/base", "revision": OTHER_REVISION}
    (tmp_path / "adapter_config.json").write_text(json.dumps(recorded))
    adapter._read_adapter_config(tmp_path)
