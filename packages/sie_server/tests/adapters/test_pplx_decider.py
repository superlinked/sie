"""Decision request bounds, faithful output semantics and native head behavior."""

import json
from types import SimpleNamespace

import pytest
import torch
from sie_server.adapters.errors import InputTooLongError
from sie_server.adapters.pplx_decider.adapter import PerplexityDecisionAdapter
from sie_server.adapters.pplx_decider.model import (
    CHUNKED_PROTOCOL,
    JOINT_PROTOCOL,
    DecisionModel,
    checkpoint_config,
)
from sie_server.adapters.pplx_decider.questions import (
    CONTEXT_END,
    answer,
    chunked_context_messages,
    chunked_question_text,
    describe,
    joint_messages,
    messages,
    neutralize,
    parse_questions,
)
from sie_server.core.batcher import BatchConfig, BatchFormer
from sie_server.core.extract_cost import adapter_extract_item_costs, build_extract_prepared_items
from sie_server.types.inputs import InvalidInputError, Item


def choice(**changes):
    return {"type": "choice", "instructions": "Pick", "criteria": {"a": None, "b": "second"}, **changes}


@pytest.mark.parametrize(
    "definition",
    [
        {},
        {"type": "other"},
        choice(criteria={}),
        choice(criteria={str(i): None for i in range(256)}),
        choice(criteria={"": None}),
        choice(criteria={1: None}),
        choice(images=[]),
        {"type": "score", "criteria": ["only"]},
        {"type": "score", "criteria": ["a", None]},
        {"type": "noul", "criteria": {"other": "bad"}},
        {"type": "noul", "criteria": []},
    ],
)
def test_invalid_questions_fail_before_tokenization(definition):
    with pytest.raises(InvalidInputError):
        parse_questions({"q": definition})


@pytest.mark.parametrize("value", [False, 0])
def test_falsey_non_content_is_not_treated_as_an_omitted_instruction(value):
    with pytest.raises(InvalidInputError, match="instructions"):
        parse_questions({"q": choice(instructions=value)})
    for key in ("false", "true"):
        with pytest.raises(InvalidInputError, match="descriptions"):
            parse_questions({"q": {"type": "noul", "criteria": {key: value}}})


def test_question_limits_are_aggregate():
    with pytest.raises(InvalidInputError, match="1 to 32"):
        parse_questions({str(i): choice() for i in range(33)})
    with pytest.raises(InvalidInputError, match="1024-option"):
        parse_questions({str(i): choice(criteria={str(j): None for j in range(255)}) for i in range(5)})
    with pytest.raises(InvalidInputError, match="character"):
        parse_questions({str(i): choice(instructions="a" * 40_000) for i in range(2)})


def test_reference_prompt_preserves_json_and_option_order():
    question = parse_questions({"q": {"type": "choice", "criteria": {"z": {"label": "é"}, "a": None}}})[0]
    result = messages(describe({"state": ["é", 1]}, 100), question, ("A", "B"))
    assert result[0]["content"].startswith("Classify the supplied state")
    assert result[1]["content"] == [
        {
            "type": "text",
            "text": (
                'State:\n{"state": ["é", 1]}\n\nQuestion:\nChoose the best matching option.\n\nOptions:\n'
                'A: z: {"label": "é"}\nB: a\n\nReturn only the letter code of the best option.'
            ),
        }
    ]


@pytest.mark.parametrize("value", ["abcdef", {"long": "abcdef"}, ["abcdef"]])
def test_character_budget_rejects_without_truncating(value):
    with pytest.raises(InputTooLongError):
        describe(value, 3)


def test_non_json_and_cycles_are_refused():
    for value in ({"bad": float("nan")}, {"bad": object()}):
        with pytest.raises(InvalidInputError):
            describe(value, 100)
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(InvalidInputError):
        describe(cyclic, 100)


def test_all_answer_types_and_reference_confidence():
    questions = parse_questions(
        {
            "choice": {"type": "choice", "criteria": {"first": None, "second": None, "third": None}},
            "noul": {"type": "noul"},
            "score": {"type": "score", "criteria": ["low", "medium", "high"]},
        }
    )
    picked = answer(questions[0], [0.1, 0.8, 0.1])
    assert picked["choice"] == "second"
    assert picked["confidence"] == pytest.approx(0.7)
    assert answer(questions[1], [0.2, 0.8]) == {"type": "noul", "noul": 0.8, "answer": True, "confidence": 0.8}
    scored = answer(questions[2], [0.1, 0.1, 0.8])
    assert scored["score"] == pytest.approx(1.7)
    assert scored["confidence"] == pytest.approx(0.55)
    assert scored["legend"] == {"0": "low", "1": "medium", "2": "high"}
    only = parse_questions({"only": {"type": "choice", "criteria": {"sole": None}}})[0]
    assert answer(only, [1.0])["confidence"] == 1.0


@pytest.mark.parametrize("values", [[0, 0], [-1, 2], [float("nan"), 1], [float("inf"), 0], [1]])
def test_invalid_model_probabilities_fail(values):
    with pytest.raises(ValueError, match="Decision model"):
        answer(parse_questions({"q": choice()})[0], values)


class Backbone(torch.nn.Module):
    def forward(self, input_ids, attention_mask, *, use_cache):
        assert use_cache is False
        # Deterministic full-row representation; sensitive to padding and text.
        values = input_ids.float() * attention_mask
        hidden = torch.stack((values, values.cumsum(-1)), -1)
        return SimpleNamespace(last_hidden_state=hidden)


def model(pooling="last", temperature=2.0):
    head = torch.nn.Linear(2, 255, bias=False)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[0, 0] = 0.1
        head.weight[1, 1] = 0.1
    return DecisionModel(Backbone(), head, {"pooling": pooling, "temperature": temperature})


def test_native_head_uses_saved_temperature_once_and_masks_unavailable_options():
    inputs = {"input_ids": torch.tensor([[0, 1, 3], [1, 3, 2]]), "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]])}
    actual = model()(inputs, [2, 1])
    expected = torch.tensor([0.3, 0.4]).div(2).softmax(-1)
    torch.testing.assert_close(actual[0, :2], expected)
    assert actual[0, 2:].count_nonzero() == 0
    assert actual[1, 0] == 1
    assert actual[1, 1:].count_nonzero() == 0


def test_mean_pooling_excludes_left_padding():
    inputs = {"input_ids": torch.tensor([[99, 1, 3]]), "attention_mask": torch.tensor([[0, 1, 1]])}
    expected = torch.tensor([0.2, 0.25]).div(2).softmax(-1)
    torch.testing.assert_close(model("mean")(inputs, [2])[0, :2], expected)


def test_nonfinite_logits_fail_before_answer():
    broken = model()
    with torch.no_grad():
        broken.readout.weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="logits"):
        broken(
            {"input_ids": torch.ones(1, 2, dtype=torch.long), "attention_mask": torch.ones(1, 2, dtype=torch.long)}, [2]
        )


class Processor:
    tokenizer = SimpleNamespace(pad_token_id=0)

    def apply_chat_template(self, chat, **kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        return chat[1]["content"][0]["text"]

    def __call__(self, *, text, images, padding, truncation, return_tensors):
        assert images is None
        assert padding is True
        assert truncation is False
        assert return_tensors == "pt"
        assert len(text) == 1
        ids = torch.tensor([[1 + ord(c) % 4 for c in text[0]]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def adapter(window=512, budget=512):
    result = PerplexityDecisionAdapter("unused", max_seq_length=window, max_forward_tokens=budget)
    result._model = model()
    result._processor = Processor()
    result._tokenizer = result._processor.tokenizer
    result._codes = ("A", "B")
    result._device = "cpu"
    return result


@pytest.mark.asyncio
async def test_normal_text_and_structured_states_share_worker_batch_with_exact_forward_bounds():
    instance = adapter()
    schema = {"choice": choice(), "noul": {"type": "noul"}}
    items = [Item(text="refund please"), Item(metadata={"state": {"message": "refund please"}})]
    costs = adapter_extract_item_costs(instance, items, output_schema=schema)
    batcher = BatchFormer(BatchConfig(max_batch_tokens=8192, max_batch_wait_ms=0))
    for prepared in build_extract_prepared_items(items, item_costs=costs):
        await batcher.submit(prepared, prepared.original_index)
    batch = batcher.try_get_batch()
    assert batch is not None
    assert batch.size == 2
    assert batcher.pending_count == 0
    forwarded = []
    original = instance._forward

    def observe(rows):
        forwarded.append(rows)
        return original(rows)

    instance._forward = observe
    result = instance.extract([items[i] for i in batch.metadata], output_schema=schema)
    assert result.errors == [None, None]
    assert any(len(rows) > 1 for rows in forwarded)
    assert all(len(rows) * max(row.length for row in rows) <= 512 for rows in forwarded)
    assert result.input_token_counts == [
        sum(row.length for rows in forwarded for row in rows if row.item == i) for i in range(2)
    ]
    assert result.input_token_counts != [costs[i] for i in batch.metadata]


def test_cost_estimates_account_for_repeated_questions_and_preserve_invalid_item_isolation():
    instance = adapter()
    schema = {"q": choice()}
    items = [Item(text="ok"), Item(metadata={"state": {"bad": float("nan")}}), Item(text="x" * 40_000)]
    costs = instance.extract_item_costs(items, output_schema=schema)
    assert costs[1:] == [32_768 * 4] * 2
    assert instance.extract_item_costs(items[:1], output_schema={"q": choice(), "r": choice()}) == [2 * costs[0]]
    assert instance.extract_item_costs(items[:1], output_schema={"q": choice(instructions="x" * 1000)})[0] > costs[0]
    result = instance.extract(items, output_schema=schema)
    assert result.errors[0] is None
    assert [error.code for error in result.errors[1:]] == ["INVALID_INPUT", "INPUT_TOO_LONG"]
    assert result.input_token_counts[1:] == [0, 0]


def test_extract_sorts_and_splits_complete_rows_preserving_item_question_order_and_usage():
    instance = adapter(budget=512)
    schema = {"later": choice(), "earlier": {"type": "noul", "instructions": "?"}}
    items = [Item(id="a", text="a"), Item(id="b", text="b" * 60), Item(id="c", metadata={"state": ["c"]})]
    forwarded = []
    original = instance._forward

    def observe(rows):
        forwarded.append([(row.item, row.question.id, row.length) for row in rows])
        return original(rows)

    instance._forward = observe
    output = instance.extract(items, output_schema=schema)
    assert output.errors == [None] * 3
    assert all(list(data) == ["later", "earlier"] for data in output.data)
    assert len(forwarded) > 1
    assert all(len(batch) <= 8 and len(batch) * max(row[2] for row in batch) <= 512 for batch in forwarded)
    assert output.input_token_counts == [
        sum(row[2] for batch in forwarded for row in batch if row[0] == i) for i in range(3)
    ]
    for index, item in enumerate(items):
        individual = instance.extract([item], output_schema=schema)
        assert output.data[index] == individual.data[0]


def test_an_oversized_later_question_runs_none_of_that_items_rows():
    instance = adapter(window=200)
    schema = {"short": choice(), "long": choice(instructions="x" * 120)}
    result = instance.extract([Item(text="x" * 100), Item(text="")], output_schema=schema)
    assert result.errors[0].code == "INPUT_TOO_LONG"
    assert result.input_token_counts[0] == 0
    assert result.data[0] == {}


@pytest.mark.parametrize(
    "options", [{"temperature": 1}, {"lora": "a"}, {"overflow_policy": "truncate"}, {"unknown": False}]
)
def test_unsupported_options_are_not_ignored(options):
    with pytest.raises(InvalidInputError):
        adapter().extract([Item(text="x")], output_schema={"q": choice()}, options=options)


@pytest.mark.parametrize("options", [False, 0, [], ""])
def test_falsey_non_object_options_are_rejected(options):
    with pytest.raises(InvalidInputError, match="object"):
        adapter().extract([Item(text="x")], output_schema={"q": choice()}, options=options)


def test_invalid_items_are_isolated_from_valid_states():
    instance = adapter()
    out = instance.extract(
        [Item(text="ok"), Item(text="text", metadata={"state": "ambiguous"}), Item(metadata={"state": 1})],
        output_schema={"q": choice()},
    )
    assert out.errors[0] is None
    assert [error.code for error in out.errors[1:]] == ["INVALID_INPUT", "INVALID_INPUT"]
    assert out.input_token_counts[0] > 0
    assert out.input_token_counts[1:] == [0, 0]


def test_unload_releases_all_owned_components():
    instance = adapter()
    instance.unload()
    assert instance._model is instance._processor is instance._tokenizer is instance._device is None


def checkpoint():
    return {
        "format_version": 1,
        "revision": "a" * 40,
        "codes": [str(i) for i in range(255)],
        "token_ids": list(range(255)),
        "temperature": 1.2,
        "pooling": "last",
        "attention_mode": "noncausal_full_attention",
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"format_version": True},
        {"revision": "main"},
        {"codes": ["A"] * 255},
        {"token_ids": [0] * 255},
        {"temperature": False},
        {"temperature": float("nan")},
        {"temperature": 0},
        {"pooling": "first"},
        {"attention_mode": "flash"},
    ],
)
def test_invalid_checkpoint_semantics_are_rejected_before_weights(tmp_path, changes):
    (tmp_path / "decision_config.json").write_text(json.dumps(checkpoint() | changes))
    with pytest.raises(ValueError, match=r"checkpoint|Checkpoint"):
        checkpoint_config(tmp_path)


# ---------------------------------------------------------------------------
# Format 2: joint protocol v3 (pplx-decider-flash-v1.2)
# ---------------------------------------------------------------------------


MARKER = JOINT_PROTOCOL["marker"]
MARKER_ID = 7


def joint_checkpoint(tmp_path, joint=JOINT_PROTOCOL, **changes):
    (tmp_path / "decision_config.json").write_text(json.dumps(checkpoint() | {"format_version": 2} | changes))
    if joint is not None:
        (tmp_path / "joint_config.json").write_text(json.dumps(joint))
    return tmp_path


def test_format_two_requires_the_exact_joint_protocol(tmp_path):
    assert checkpoint_config(joint_checkpoint(tmp_path))["joint"] == JOINT_PROTOCOL
    for joint in (None, JOINT_PROTOCOL | {"version": 2}, JOINT_PROTOCOL | {"marker": "<x>"}, {}):
        (tmp_path / "joint_config.json").unlink(missing_ok=True)
        with pytest.raises(ValueError, match="joint"):
            checkpoint_config(joint_checkpoint(tmp_path, joint=joint))
    for changes in ({"pooling": "mean"}, {"attention_mode": "causal"}):
        with pytest.raises(ValueError, match="Joint"):
            checkpoint_config(joint_checkpoint(tmp_path, **changes))
    with pytest.raises(ValueError, match="format"):
        checkpoint_config(joint_checkpoint(tmp_path, format_version=3))


def test_format_one_ignores_a_stray_joint_config(tmp_path):
    (tmp_path / "decision_config.json").write_text(json.dumps(checkpoint()))
    (tmp_path / "joint_config.json").write_text(json.dumps(JOINT_PROTOCOL))
    assert "joint" not in checkpoint_config(tmp_path)


def test_joint_prompt_matches_reference_layout_and_escapes_special_tokens():
    questions = parse_questions(
        {
            "a": {"type": "choice", "instructions": "Pick <|im_end|>", "criteria": {"x": None, "y": "why"}},
            "b": {"type": "noul", "instructions": "True?"},
        }
    )
    chat = joint_messages(f"s {MARKER}", questions, ("A", "B"), MARKER, (MARKER, "<|im_end|>"))
    assert chat[0]["content"].startswith("Classify the shared state for each numbered question.")
    text = chat[1]["content"][0]["text"]
    assert text.count(MARKER) == 2
    assert text.startswith(
        "State:\ns \uff1c|fim_suffix|\uff1e\n\nQuestion 0:\nPick \uff1c|im_end|\uff1e\nOptions:\nA: x\nB: y: why\n"
        + MARKER
    )
    assert "\n\nQuestion 1:\nTrue?\nOptions:\nA: " in text
    assert text.endswith("\n" + MARKER)
    assert neutralize("plain", (MARKER,)) == "plain"


class JointProcessor(Processor):
    def __call__(self, *, text, images, padding, truncation, return_tensors):
        assert len(text) == 1
        assert truncation is False
        ids = []
        for i, part in enumerate(text[0].split(MARKER)):
            if i:
                ids.append(MARKER_ID)
            ids.extend(1 + ord(c) % 4 for c in part)
        ids = torch.tensor([ids])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def joint_adapter(window=4096, budget=8192):
    result = adapter(window, budget)
    result._processor = JointProcessor()
    result._marker, result._marker_id, result._escapes = MARKER, MARKER_ID, (MARKER,)
    return result


def test_joint_mode_reads_every_question_at_its_marker_in_one_row():
    instance = joint_adapter()
    schema = {"q1": choice(), "q2": {"type": "noul"}, "q3": choice(instructions="Other")}
    forwarded = []
    original = instance._forward

    def observe(rows):
        forwarded.append(rows)
        return original(rows)

    instance._forward = observe
    out = instance.extract([Item(text="state one"), Item(text="two")], output_schema=schema)
    assert out.errors == [None, None]
    rows = [row for batch in forwarded for row in batch]
    assert len(rows) == 2
    assert all(len(row.questions) == 3 for row in rows)
    for row in rows:
        assert [int(row.inputs["input_ids"][m]) for m in row.markers] == [MARKER_ID] * 3
    assert out.input_token_counts == [row.length for row in sorted(rows, key=lambda row: row.item)]
    assert list(out.data[0]) == ["q1", "q2", "q3"]
    # Readouts differ per marker: cumulative hidden state grows along the row.
    assert out.data[0]["q1"]["probabilities"] != out.data[0]["q3"]["probabilities"]


def test_joint_forward_gathers_markers_under_left_padding():
    instance = joint_adapter()
    rows = instance._item_rows(0, Item(text="a"), parse_questions({"q": choice(), "r": choice()}))
    rows += instance._item_rows(1, Item(text="a much longer state"), parse_questions({"q": choice()}))
    batched = instance._forward(rows)
    alone = [values for row in rows for values in instance._forward([row])]
    torch.testing.assert_close(torch.tensor(batched), torch.tensor(alone))


def test_joint_rows_bisect_by_question_keeping_the_full_state():
    instance = joint_adapter(window=400)
    schema = {str(i): choice(instructions="x" * 60) for i in range(6)}
    rows = instance._item_rows(0, Item(text="shared state"), parse_questions(schema))
    assert len(rows) > 1
    assert [q.id for row in rows for q in row.questions] == [str(i) for i in range(6)]
    assert all(row.length <= 400 and len(row.markers) == len(row.questions) for row in rows)
    out = instance.extract([Item(text="shared state")], output_schema=schema)
    assert out.errors == [None]
    assert list(out.data[0]) == list(schema)


def test_joint_single_question_over_the_window_fails_without_truncation():
    instance = joint_adapter(window=200)
    out = instance.extract([Item(text="x" * 300), Item(text="ok")], output_schema={"q": choice()})
    assert out.errors[0].code == "INPUT_TOO_LONG"
    [row] = joint_adapter(window=4000)._item_rows(0, Item(text="x" * 300), parse_questions({"q": choice()}))
    assert f"need {row.length} tokens; the model reads at most 200." in out.errors[0].message
    assert out.errors[1] is None
    assert out.input_token_counts[0] == 0


def test_joint_and_single_rows_never_share_a_forward():
    instance = joint_adapter()
    joint = instance._item_rows(0, Item(text="a"), parse_questions({"q": choice()}))
    instance._marker = None
    single = instance._item_rows(1, Item(text="a"), parse_questions({"q": choice()}))
    with pytest.raises(ValueError, match="Joint"):
        instance._forward(joint + single)


# ---------------------------------------------------------------------------
# Format 2: chunked protocol v4 (pplx-decider-v1.3)
# ---------------------------------------------------------------------------


SEPARATOR = CHUNKED_PROTOCOL["separator"]
SEPARATOR_ID = 9


def test_format_two_accepts_the_exact_chunked_protocol(tmp_path):
    assert checkpoint_config(joint_checkpoint(tmp_path, joint=CHUNKED_PROTOCOL))["joint"] == CHUNKED_PROTOCOL
    variants = (
        {k: v for k, v in CHUNKED_PROTOCOL.items() if k != "separator"},
        CHUNKED_PROTOCOL | {"separator": "<x>"},
        CHUNKED_PROTOCOL | {"template": JOINT_PROTOCOL["template"]},
        JOINT_PROTOCOL | {"separator": SEPARATOR},
    )
    for joint in variants:
        with pytest.raises(ValueError, match="joint"):
            checkpoint_config(joint_checkpoint(tmp_path, joint=joint))


def test_chunked_prompt_matches_reference_layout_and_escapes_markers():
    question = parse_questions(
        {"a": {"type": "choice", "instructions": f"Pick {SEPARATOR}", "criteria": {"x": None, "y": "why"}}}
    )[0]
    escapes = (SEPARATOR, MARKER)
    assert chunked_question_text(question, ("A", "B"), escapes) == (
        "Question:\nPick \uff1c|fim_middle|\uff1e\nOptions:\nA: x\nB: y: why"
    )
    chat = chunked_context_messages(f"s {MARKER}", escapes)
    assert chat[0]["content"].startswith("Classify the shared state for each question.")
    assert chat[1]["content"][0]["text"] == "State:\ns \uff1c|fim_suffix|\uff1e" + CONTEXT_END


class ChunkedProcessor:
    """Template wraps the turn; the adapter must cut the context at the sentinel and tokenize each piece alone."""

    def __init__(self):
        self.tokenizer = SimpleNamespace(pad_token_id=0, encode=self.encode)

    @staticmethod
    def _ids(text):
        return [1 + ord(c) % 4 for c in text]

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return self._ids(text)

    def apply_chat_template(self, chat, **kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": False, "enable_thinking": False}
        return "<s>" + chat[0]["content"] + "<u>" + chat[1]["content"][0]["text"].strip() + "<end>"

    def __call__(self, *, text, images, padding, truncation, return_tensors):
        assert images is None
        assert padding is False
        assert truncation is False
        assert len(text) == 1
        assert CONTEXT_END not in text[0]
        ids = torch.tensor([self._ids(text[0])])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def chunked_adapter(window=4096, budget=8192):
    result = adapter(window, budget)
    result._processor = ChunkedProcessor()
    result._tokenizer = result._processor.tokenizer
    result._marker, result._marker_id = MARKER, MARKER_ID
    result._separator_id, result._escapes = SEPARATOR_ID, (SEPARATOR, MARKER)
    return result


def test_chunked_mode_gives_every_question_its_own_row_over_the_shared_context():
    instance = chunked_adapter()
    schema = {"q1": choice(), "q2": {"type": "noul"}, "q3": choice(instructions="Other")}
    rows = instance._item_rows(0, Item(text="state one  "), parse_questions(schema))
    assert [[q.id for q in row.questions] for row in rows] == [["q1"], ["q2"], ["q3"]]
    processor = instance._processor
    context = processor._ids("<s>" + chunked_context_messages("", ())[0]["content"] + "<u>State:\nstate one  ")
    for row, question in zip(rows, parse_questions(schema), strict=True):
        ids = row.inputs["input_ids"].tolist()
        tail = processor._ids(chunked_question_text(question, instance._codes, instance._escapes))
        assert ids == [*context, SEPARATOR_ID, *tail, MARKER_ID]
        assert row.markers == (len(ids) - 1,)
        assert row.inputs["attention_mask"].all()


def test_chunked_answers_do_not_depend_on_the_other_questions():
    instance = chunked_adapter()
    alone = instance.extract([Item(text="state")], output_schema={"q": choice()})
    mixed = instance.extract(
        [Item(text="state")], output_schema={"z": choice(instructions="Longer other"), "q": choice()}
    )
    assert mixed.errors == alone.errors == [None]
    assert mixed.data[0]["q"] == alone.data[0]["q"]
    assert list(mixed.data[0]) == ["z", "q"]
    assert mixed.input_token_counts[0] > alone.input_token_counts[0]


def test_chunked_question_over_the_window_fails_without_truncation():
    instance = chunked_adapter(window=400, budget=400)
    out = instance.extract([Item(text="x" * 400), Item(text="ok")], output_schema={"q": choice()})
    assert out.errors[0].code == "INPUT_TOO_LONG"
    [row] = chunked_adapter(window=4000)._item_rows(0, Item(text="x" * 400), parse_questions({"q": choice()}))
    assert f"need {row.length} tokens; the model reads at most 400." in out.errors[0].message
    assert out.errors[1] is None
    assert out.input_token_counts[0] == 0
