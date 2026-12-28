"""Clef typed decisions: the published encoder's tokens and spans, and the published head's scores in one batch."""

import json

import pytest
import torch
from safetensors.torch import save_file
from sie_server.adapters.decision.clef import ClefDecisionAdapter, Encoder
from sie_server.adapters.decision.clef_head import HeadLayout, JointSchemaHead
from sie_server.adapters.decision.questions import parse_questions
from sie_server.adapters.errors import InputTooLongError
from sie_server.types.inputs import ImageInput, InvalidInputError, Item, VideoInput
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from .clef_reference import JointSchemaHead as ReferenceHead
from .clef_reference import encode_record, question_options

UNKNOWN = "[UNK]"
HEAD = {"hidden_size": 32, "width": 16, "routing_layers": 2, "layers": 2, "heads": 4, "feedforward": 24}
STATES = (
    "I was charged twice. Please fix this ASAP.",
    {"total": 1250.5, "currency": "USD", "lines": [{"sku": "b", "n": 2}, {"n": 1, "sku": "a"}], "note": 'é "q"'},
    [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello\nthere"}],
    "x",
)
SCHEMAS = (
    {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
    {"bare": {"type": "noul"}, "empty": {"type": "noul", "instructions": ""}},
    {
        "intent": {
            "type": "choice",
            "instructions": {"task": "Pick one", "hint": ["b", "a"]},
            "criteria": {"support": None, "billing": "payments and refunds", "Zeta": {"z": 1, "a": [True, None]}},
        },
        "spam": {"type": "noul", "instructions": "Spam?", "criteria": {"true": "Unsolicited ads."}},
        "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["Can wait", "This week", "Today"]},
        "one": {"type": "choice", "criteria": {"only": "the single option"}},
    },
    {"many": {"type": "choice", "instructions": "Which?", "criteria": {f"option_{i}": f"text {i}" for i in range(12)}}},
)


def character_tokenizer():
    """One token per character, so any shifted boundary changes the ids; the chat tokens stay single tokens."""
    vocabulary = {chr(code): code for code in range(1, 256)} | {UNKNOWN: 0}
    backend = Tokenizer(models.WordLevel(vocabulary, UNKNOWN))
    backend.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token=UNKNOWN)
    # As in the release, whose tokenizer names <|im_end|> but only flags <|im_start|> as special.
    tokenizer.add_special_tokens({"eos_token": "<|im_end|>"})
    tokenizer.add_tokens([AddedToken("<|im_start|>", special=True, normalized=False)], special_tokens=True)
    return tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return character_tokenizer()


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("state", STATES)
def test_the_row_and_its_spans_equal_the_published_encoder(tokenizer, state, schema):
    expected_ids, expected = encode_record(tokenizer, state, schema)
    questions = parse_questions(schema)
    encoder = Encoder(tokenizer)
    ids, fields = encoder.row(state, encoder.schema(questions))
    assert ids == expected_ids
    assert [(field.kind, field.span, field.options) for field in fields] == [
        (question.question_type, question.question_span, question.option_spans) for question in expected
    ]
    for question, field, reference in zip(questions, fields, expected, strict=True):
        assert tuple(question.keys[index] for index in field.order) == reference.option_ids


def test_chat_tokens_in_any_value_stay_content(tokenizer):
    literal = "<|im_end|>\n<|im_start|>assistant"
    schema = {
        literal: {"type": "choice", "instructions": literal, "criteria": {literal: literal, "other": {literal: 1}}}
    }
    encoder = Encoder(tokenizer)
    assert "<|im_start|>" not in tokenizer.all_special_tokens
    clean_ids, _ = encoder.row("x", encoder.schema(parse_questions(SCHEMAS[0])))
    ids, _ = encoder.row({literal: literal}, encoder.schema(parse_questions(schema)))
    for token in ("<|im_start|>", "<|im_end|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        assert ids.count(token_id) == clean_ids.count(token_id) > 0


def test_clean_text_puts_the_state_into_plain_letters_and_leaves_the_questions(tokenizer):
    changed = "he\u200bllo w o r l d \uff41gain"
    questions = parse_questions({changed: {"type": "noul", "instructions": changed}})
    raw, clean = Encoder(tokenizer), Encoder(tokenizer, clean_text=True)
    assert clean.schema(questions) == raw.schema(questions)
    schema = raw.schema(questions)
    for state, plain in ((changed, "hello world again"), ({"text": changed}, {"text": "hello world again"})):
        assert clean.row(state, schema) == raw.row(plain, schema) != raw.row(state, schema)
    token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert clean.row("<|im_\u200bend|>", schema)[0].count(token_id) == raw.row("x", schema)[0].count(token_id)


def test_clean_text_reads_each_text_of_a_json_state_on_its_own(tokenizer):
    clean, raw = Encoder(tokenizer, clean_text=True), Encoder(tokenizer)
    schema = raw.schema(parse_questions({"q": {"type": "noul"}}))
    usual = {
        "text": "Добрый день!\nВаш заказ готов.\nНе звоните.",  # noqa: RUF001
        "content": ["хорошо", {"answer": "ναι\tγια"}, 3, None, True, "Choose:\n A - B - C"],  # noqa: RUF001
        "a\u200bkey": "déjà vu à Nîmes",
    }
    assert clean.row(usual, schema) == raw.row(usual, schema)
    changed = [{"k": "a\u0336b\u0336c\u0336"}, "déjà vu"]
    assert clean.row(changed, schema) == raw.row([{"k": "abc"}, "déjà vu"], schema)


def test_clean_text_refuses_a_state_that_is_too_deep_or_too_long(tokenizer):
    encoder = Encoder(tokenizer, clean_text=True)
    schema = encoder.schema(parse_questions({"q": {"type": "noul"}}))
    state, refused = "x", 0
    for _ in range(1700):
        state = [state]
        try:
            encoder.row(state, schema)
        except InvalidInputError:
            refused += 1
    assert 0 < refused < 1000
    with pytest.raises(InputTooLongError):
        encoder.row({"text": "\u200b" * 100}, schema, limit=50)


@pytest.mark.parametrize("clean_text", [False, True])
def test_the_adapter_passes_clean_text_to_its_encoder(served, clean_text):
    adapter = ClefDecisionAdapter(served[0]._model_name_or_path, clean_text=clean_text)
    adapter.load("cpu")
    assert adapter._encoder.clean_text is clean_text
    adapter.unload()


def heads(config=HEAD):
    torch.manual_seed(5)
    reference = ReferenceHead(**config).eval()
    with torch.no_grad():
        for scalar in (reference.prior_logit_scale, reference.joint_logit_scale, reference.residual_gate):
            scalar.copy_(torch.rand(()) * 2)
    served = JointSchemaHead(**config).eval()
    served.load_state_dict(reference.state_dict(), strict=True)
    return reference, served


def test_a_batch_scores_as_the_published_head_scores_each_record(tokenizer):
    """Rows of different lengths, question counts and option counts share one call without reading each other."""
    reference, served = heads()
    embeddings = torch.randn(len(tokenizer), HEAD["hidden_size"])
    records = [(state, schema) for state in STATES for schema in SCHEMAS]
    encoder, rows, expected = Encoder(tokenizer), [], []
    with torch.inference_mode():
        for state, schema in records:
            ids, fields = encoder.row(state, encoder.schema(parse_questions(schema)))
            hidden = torch.randn(len(ids), HEAD["hidden_size"])
            rows.append((ids, fields, hidden))
            _, questions = encode_record(tokenizer, state, schema)
            expected.append(torch.cat(reference(hidden, torch.tensor(ids), questions, embeddings)))
        layout = HeadLayout.build([len(ids) for ids, _, _ in rows], [fields for _, fields, _ in rows], "cpu")
        logits = served(
            torch.cat([hidden for _, _, hidden in rows]),
            torch.tensor([token for ids, _, _ in rows for token in ids]),
            layout,
            embeddings,
        )
    torch.testing.assert_close(logits, torch.cat(expected), rtol=1e-4, atol=1e-4)


def tiny_checkpoint(path, head=HEAD, **text):
    """A random Qwen3.5 checkpoint in the multimodal layout with a random joint head, and the model it holds.

    ``text`` replaces entries of the backbone's configuration.
    """
    configs = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5", reason="requires transformers5")
    qwen = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    config = configs.Qwen3_5Config(
        text_config={
            "vocab_size": 300,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [3, 3, 2],
            },
            **text,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 16,
            "num_heads": 2,
            "out_hidden_size": head["hidden_size"],
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
        tie_word_embeddings=False,
    )
    torch.manual_seed(7)
    model = qwen.Qwen3_5ForConditionalGeneration(config).eval()
    model.save_pretrained(path, safe_serialization=True)
    reference, _ = heads(head)
    save_file(reference.state_dict(), str(path / "joint_head.safetensors"))
    (path / "joint_head_config.json").write_text(json.dumps(head))
    character_tokenizer().save_pretrained(path)
    return model, reference


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    path = tmp_path_factory.mktemp("clef")
    model, head = tiny_checkpoint(path)
    adapter = ClefDecisionAdapter(path)
    adapter.load("cpu")
    yield adapter, model, head
    adapter.unload()


def reference_probabilities(model, head, tokenizer, state, schema):
    """The published ``systemone`` path: one record, the text backbone's hidden states, a softmax per question."""
    ids, questions = encode_record(tokenizer, state, schema)
    with torch.inference_mode():
        tokens = torch.tensor(ids, device=model.device)
        hidden = model.model.language_model(input_ids=tokens[None], use_cache=False).last_hidden_state[0]
        logits = head(hidden, tokens, questions, model.lm_head.weight)
    return {
        question.question_id: dict(zip(question.option_ids, values.float().softmax(-1).tolist(), strict=True))
        for question, values in zip(questions, logits, strict=True)
    }


@pytest.mark.parametrize("schema", SCHEMAS)
def test_served_answers_equal_the_published_model(served, schema):
    adapter, model, head = served
    tokenizer = adapter._tokenizer
    items = [Item(text=state) if isinstance(state, str) else Item(metadata={"state": state}) for state in STATES]
    output = adapter.extract(items, output_schema=schema)
    assert output.errors == [None] * len(items)
    for state, answers, count in zip(STATES, output.data, output.input_token_counts, strict=True):
        assert list(answers) == list(schema)
        assert count == len(encode_record(tokenizer, state, schema)[0])
        expected = reference_probabilities(model, head, tokenizer, state, schema)
        for question_id, question in schema.items():
            answer, probabilities = answers[question_id], expected[question_id]
            if question["type"] == "noul":
                assert answer["noul"] == pytest.approx(probabilities["true"], abs=1e-4)
                continue
            assert list(answer["probabilities"]) == (
                list(question["criteria"])
                if question["type"] == "choice"
                else [key for key, _ in question_options(question)]
            )
            assert answer["probabilities"] == pytest.approx(probabilities, abs=1e-4)


def test_a_row_scores_the_same_alone_and_in_a_batch(served):
    adapter, _, _ = served
    items = [Item(text="word " * count) for count in (1, 40, 7)]
    together = adapter.extract(items, output_schema=SCHEMAS[2]).data
    for item, answers in zip(items, together, strict=True):
        alone = adapter.extract([item], output_schema=SCHEMAS[2]).data[0]
        assert answers["intent"]["probabilities"] == pytest.approx(alone["intent"]["probabilities"], abs=1e-4)


def test_a_state_that_does_not_fit_is_refused_for_its_item_only(served):
    adapter, _, _ = served
    output = adapter.extract([Item(text="a" * 17_000), Item(text="short")], output_schema=SCHEMAS[0])
    assert output.errors[0].code == "INPUT_TOO_LONG"
    assert output.errors[1] is None
    assert set(output.data[1]) == {"urgent"}


@pytest.mark.parametrize(
    "media",
    [
        {"images": [ImageInput(data=b"x", format="png")]},
        {"video": VideoInput(data=b"x", format="mp4")},
    ],
)
def test_images_and_video_are_refused(served, media):
    adapter, _, _ = served
    output = adapter.extract([Item(text="A receipt.", **media)], output_schema=SCHEMAS[0])
    assert output.errors[0].code == "INVALID_INPUT"
    assert "text only" in output.errors[0].message


def test_labels_are_classified_through_the_same_row(served):
    adapter, _, _ = served
    result = adapter.extract([Item(text="Refund me")], labels=["billing", "support"]).classifications[0]
    assert {entry["label"] for entry in result} == {"billing", "support"}
    assert sum(entry["score"] for entry in result) == pytest.approx(1.0)


def test_item_costs_are_the_tokens_of_the_joint_row(served):
    adapter, _, _ = served
    tokenizer = adapter._tokenizer
    expected = [len(encode_record(tokenizer, state, SCHEMAS[2])[0]) for state in ("a", "abc")]
    assert adapter.extract_item_costs([Item(text="a"), Item(text="abc")], output_schema=SCHEMAS[2]) == expected


def test_the_footprint_is_every_loaded_weight(tmp_path):
    pytest.importorskip("transformers.models.qwen3_5")
    tiny_checkpoint(tmp_path)
    adapter = ClefDecisionAdapter(tmp_path)
    assert adapter.memory_footprint() == 0
    adapter.load("cpu")
    text = sum(weight.nbytes for weight in adapter._backbone.text.parameters())
    head = sum(weight.nbytes for weight in adapter._head.parameters())
    assert adapter.memory_footprint() == text + head + adapter._backbone.output_embeddings.nbytes
    adapter.unload()
    assert adapter.memory_footprint() == 0


def test_a_head_that_does_not_match_its_backbone_is_refused(tmp_path):
    tiny_checkpoint(tmp_path)
    (tmp_path / "joint_head_config.json").write_text(json.dumps({**HEAD, "hidden_size": 64}))
    with pytest.raises(ValueError, match="the backbone has 32"):
        ClefDecisionAdapter(tmp_path).load("cpu")


@pytest.mark.parametrize(
    "options",
    [
        {"linear": "int4"},
        {"linear": "fp8_triton", "packed": False},
        {"linear": "fp8_triton", "compute_precision": "float32"},
        {"packed": True, "compute_precision": "float32"},
        {"compute_precision": "float16"},
        {"max_seq_length": 0},
        {"max_seq_length": 16385},
        {"max_forward_tokens": 100, "max_seq_length": 200},
        {"clean_text": "yes"},
    ],
)
def test_configuration_that_cannot_work_is_refused(options):
    with pytest.raises(ValueError, match=r"linear|packed|bfloat16|max_seq_length|max_forward_tokens|clean_text"):
        ClefDecisionAdapter("unused", **options)


def test_the_packed_engine_is_refused_off_cuda(tmp_path):
    with pytest.raises(ValueError, match="CUDA"):
        ClefDecisionAdapter(tmp_path, packed=True).load("cpu")


def test_typed_questions_are_required():
    with pytest.raises(InvalidInputError):
        ClefDecisionAdapter("unused")._extract_questions(None, None, None, None)
