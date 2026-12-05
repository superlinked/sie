"""Independent attention math and engine-boundary checks for typed decisions."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests
import torch
import transformers
from sie_server.adapters._generation_base import GenerationAdapter
from sie_server.adapters.decision import knowline, qwen
from sie_server.adapters.decision.base import Row
from sie_server.adapters.decision.questions import parse_questions
from sie_server.adapters.decision.qwen import QwenDecisionAdapter, QwenReadout, d3_contract, prefix_attention
from sie_server.adapters.sglang.decision import SGLangDecisionAdapter
from sie_server.types.inputs import InvalidInputError, Item


def test_prefix_attention_matches_dense_block_mask_with_padding_and_grouped_heads():
    torch.manual_seed(91)
    query = torch.randn(2, 4, 9, 8, dtype=torch.float64)
    key, value = (torch.randn(2, 2, 9, 8, dtype=torch.float64) for _ in range(2))
    bounds = ((2, 5), (0, 3))
    actual, weights = prefix_attention(None, query, key, value, bounds, scaling=0.25)
    dense = torch.zeros(2, 1, 9, 9, dtype=torch.bool)
    for row, (first, end) in enumerate(bounds):
        dense[row, :, first:end, first:end] = True
        dense[row, :, end:, first:] = True
    expected = torch.nn.functional.scaled_dot_product_attention(
        query, key.repeat_interleave(2, 1), value.repeat_interleave(2, 1), attn_mask=dense, scale=0.25
    ).transpose(1, 2)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    assert weights is None


def test_d3_rejects_ambiguous_or_oversized_score_levels():
    adapter = QwenDecisionAdapter("unused", decision_format="d3")
    assert adapter._parse_questions({"score": {"type": "score", "criteria": ["low", "high"]}})
    with pytest.raises(InvalidInputError, match="distinct"):
        adapter._parse_questions({"score": {"type": "score", "criteria": ["low", "low"]}})
    with pytest.raises(InvalidInputError, match="10 levels"):
        adapter._parse_questions({"score": {"type": "score", "criteria": [str(i) for i in range(11)]}})


def scoring_adapter():
    adapter = SGLangDecisionAdapter("unused")
    adapter._engine = SimpleNamespace(server_url="http://localhost:30000", _check_loaded=Mock())
    adapter._tokenizer = object()
    adapter._session = Mock()
    adapter._code_ids = (10, 20, 30)
    return adapter


def test_sglang_scoring_reuses_engine_without_advertising_generation():
    adapter = scoring_adapter()
    assert not isinstance(adapter, GenerationAdapter)
    assert adapter.spec.outputs == ("json",)
    questions = parse_questions(
        {
            "choice": {"type": "choice", "criteria": {"left": None, "right": None, "center": None}},
            "yesno": {"type": "noul"},
        }
    )
    rows = [Row(0, (question,), {"input_ids": torch.tensor([4, 5, 6])}) for question in questions]
    adapter._session.post.return_value.json.return_value = [
        {"meta_info": {"prompt_tokens": 3, "output_token_ids_logprobs": [[[-2.0, 30], [-3.0, 10], [-1.0, 20]]]}},
        {"meta_info": {"prompt_tokens": 3, "output_token_ids_logprobs": [[[-1.0, 10], [-2.0, 20]]]}},
    ]
    actual = adapter._forward(rows)
    assert actual[0] == pytest.approx(torch.tensor([-3.0, -1.0, -2.0]).softmax(0).tolist())
    assert actual[1] == pytest.approx(torch.tensor([-2.0, -1.0]).softmax(0).tolist())
    payload = adapter._session.post.call_args.kwargs["json"]
    assert payload["input_ids"] == [[4, 5, 6], [4, 5, 6]]
    assert payload["token_ids_logprob"] == [[10, 20, 30], [10, 20]]
    assert payload["sampling_params"]["max_new_tokens"] == 1
    assert payload["sampling_params"]["presence_penalty"] == 0.0
    assert adapter._answer(questions[0], [1 / 3] * 3)["confidence"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "entries", [[[0.0, 10]], [[0.0, 10], [0.0, 10]], [[None, 10], [0.0, 20]], [[float("nan"), 10], [0.0, 20]]]
)
def test_sglang_rejects_missing_duplicate_or_nonfinite_selected_labels(entries):
    adapter = scoring_adapter()
    question = parse_questions({"q": {"type": "noul"}})[0]
    row = Row(0, (question,), {"input_ids": torch.tensor([4])})
    adapter._session.post.return_value.json.return_value = [
        {"meta_info": {"prompt_tokens": 1, "output_token_ids_logprobs": [entries]}}
    ]
    with pytest.raises(RuntimeError, match=r"selected label|nonfinite"):
        adapter._forward([row])


def test_sglang_timeout_aborts_only_its_own_decision_requests():
    adapter = scoring_adapter()
    question = parse_questions({"q": {"type": "noul"}})[0]
    rows = [Row(0, (question,), {"input_ids": torch.tensor([4])}) for _ in range(2)]
    adapter._session.post.side_effect = [requests.Timeout("deadline"), Mock()]
    with pytest.raises(requests.Timeout, match="deadline"):
        adapter._forward(rows)
    generate, abort = adapter._session.post.call_args_list
    identifiers = generate.kwargs["json"]["rid"]
    assert len(identifiers) == len(set(identifiers)) == 2
    assert abort.args == ("http://localhost:30000/abort_request",)
    assert abort.kwargs["json"] == {"rid": identifiers}


def test_sglang_calibration_applies_only_to_the_declared_question_type(monkeypatch):
    adapter = scoring_adapter()
    adapter._temperatures = {"score": 0.6944}
    monkeypatch.setattr(knowline, "prompts", lambda _, state, questions, *args, **kwargs: [[4] for _ in questions])
    questions = parse_questions(
        {
            "choose": {"type": "choice", "criteria": {"left": None, "right": None}},
            "rank": {"type": "score", "criteria": ["low", "high"]},
        }
    )
    rows = adapter._item_rows(0, Item(text="state"), questions)
    adapter._session.post.return_value.json.return_value = [
        {"meta_info": {"prompt_tokens": 1, "output_token_ids_logprobs": [[[0.0, 10], [-1.0, 20]]]}} for _ in rows
    ]
    choice, score = adapter._forward(rows)
    assert choice == pytest.approx(torch.tensor([0.0, -1.0]).softmax(0).tolist())
    assert score == pytest.approx((torch.tensor([0.0, -1.0]) / 0.6944).softmax(0).tolist())
    assert adapter._session.post.call_args.kwargs["json"]["sampling_params"]["temperature"] == 0.0


@pytest.mark.parametrize(
    "temperatures",
    [[], {"unknown": 1.0}, {"score": 0}, {"score": True}, {"noul": float("nan")}, {"choice": float("inf")}],
)
def test_sglang_rejects_invalid_checkpoint_calibration(temperatures):
    with pytest.raises(ValueError, match="temperatures"):
        SGLangDecisionAdapter("unused", temperatures=temperatures)


def test_decision_admission_is_atomic_per_item_and_preserves_order():
    adapter = scoring_adapter()
    adapter._max_seq_length, adapter._max_forward_tokens = 4, 8
    question = parse_questions({"q": {"type": "noul"}})[0]
    adapter._item_rows = lambda index, item, _: [
        Row(index, (question,), {"input_ids": torch.ones(n, dtype=torch.long)})
        for n in ([2, 5] if index == 1 else [index + 1])
    ]
    forwards = []

    def forward(rows):
        forwards.extend(row.item for row in rows)
        return [[0.25, 0.75] for _ in rows]

    adapter._forward = forward
    output = adapter.extract(
        [Item(text="first"), Item(text="oversized"), Item(text="last")], output_schema={"q": {"type": "noul"}}
    )
    assert forwards == [2, 0]
    assert output.errors[1].code == "INPUT_TOO_LONG"
    assert output.data[1] == {}
    assert output.data[0]["q"]["noul"] == output.data[2]["q"]["noul"] == 0.75
    assert output.input_token_counts == [1, 0, 3]


@pytest.mark.parametrize(
    "failure", ["nesting", "key_collision", "mapping_content", "integer_content", "boolean_content"]
)
def test_knowline_invalid_state_is_an_item_error_without_losing_healthy_neighbors(failure):
    adapter = scoring_adapter()
    adapter._codes = ("A", "B")
    adapter._tokenizer = SimpleNamespace(
        all_special_tokens=("<|im_start|>",),
        apply_chat_template=lambda turns, **_: "".join(str(turn["content"]) for turn in turns),
        encode=lambda text, **_: list(map(ord, text)),
    )
    adapter._forward = lambda rows: [[0.25, 0.75] for _ in rows]
    if failure == "nesting":
        invalid = "x"
        for _ in range(200):
            invalid = [invalid]
        expected_error = "INPUT_TOO_LONG"
    elif failure == "key_collision":
        invalid = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "lookup", "arguments": {"<|im_start|>": 1, "\uff1c|im_start|\uff1e": 2}}}
                ],
            }
        ]
        expected_error = "INVALID_INPUT"
    else:
        content = {"mapping_content": {"value": "x"}, "integer_content": 42, "boolean_content": True}[failure]
        invalid = [{"role": "user", "content": content}]
        expected_error = "INVALID_INPUT"
    output = adapter.extract(
        [Item(text="first"), Item(metadata={"state": invalid}), Item(text="last")],
        output_schema={"q": {"type": "noul"}},
    )
    assert output.errors[1].code == expected_error
    assert output.errors[0] is output.errors[2] is None
    assert output.data[1] == {}
    assert output.data[0]["q"]["noul"] == output.data[2]["q"]["noul"] == 0.75


D3_SHARED = {
    "format_version": 1,
    "format_id": "d3-code-readout-v1",
    "prompt": "d3",
    "pooling": "last",
    "readout_dtype": "float32",
}


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        ({"attention_mode": "prefix_bidir", "prompt_layout": "header-v1"}, ("prefix_bidir", "header-v1")),
        ({"attention_mode": "noncausal_full_attention", "temperature": 1.0}, ("noncausal_full_attention", "plain")),
    ],
)
def test_d3_contract_maps_supported_checkpoints_to_attention_and_layout(declared, expected):
    assert d3_contract({**D3_SHARED, **declared}) == expected


@pytest.mark.parametrize(
    "declared",
    [
        {"attention_mode": "causal", "prompt_layout": "header-v1"},
        {"attention_mode": "causal"},
        {"attention_mode": "noncausal_full_attention", "prompt_layout": "header-v1"},
        {"attention_mode": "noncausal_full_attention", "prompt_layout": "plain"},
        {"attention_mode": "prefix_bidir"},
        {"attention_mode": "prefix_bidir", "prompt_layout": "plain"},
        {"prompt_layout": "header-v1"},
    ],
)
def test_d3_contract_rejects_unknown_or_mismatched_attention_and_layout(declared):
    with pytest.raises(ValueError, match="Unsupported d3 checkpoint contract"):
        d3_contract({**D3_SHARED, **declared})


def test_d3_contract_rejects_a_different_readout_format():
    with pytest.raises(ValueError, match="Unsupported d3 checkpoint contract"):
        d3_contract({**D3_SHARED, "pooling": "mean", "attention_mode": "prefix_bidir", "prompt_layout": "header-v1"})


def fake_backbone(attn_implementation="sdpa", layer_types=("linear_attention", "full_attention")):
    config = SimpleNamespace(
        _attn_implementation=attn_implementation, layer_types=list(layer_types), num_hidden_layers=len(layer_types)
    )
    return SimpleNamespace(config=config)


def test_noncausal_readout_keeps_sdpa_and_registers_no_attention_function(monkeypatch):
    register = Mock()
    monkeypatch.setattr(transformers.AttentionInterface, "register", register)
    backbone = fake_backbone()
    readout = QwenReadout(backbone, torch.zeros(255, 4), attention_mode="noncausal_full_attention")
    assert readout.attention_mode == "noncausal_full_attention"
    assert backbone.config._attn_implementation == "sdpa"
    register.assert_not_called()


def test_prefix_readout_still_registers_and_selects_block_attention(monkeypatch):
    register = Mock()
    monkeypatch.setattr(transformers.AttentionInterface, "register", register)
    backbone = fake_backbone()
    readout = QwenReadout(backbone, torch.zeros(255, 4))
    assert readout.attention_mode == "prefix_bidir"
    assert backbone.config._attn_implementation == qwen._ATTENTION
    register.assert_called_once_with(qwen._ATTENTION, prefix_attention)


def test_readout_rejects_unknown_attention_mode():
    with pytest.raises(ValueError, match="attention_mode must be"):
        QwenReadout(fake_backbone(), torch.zeros(255, 4), attention_mode="causal")


@pytest.mark.parametrize("implementation", ["eager", "flash_attention_2", qwen._ATTENTION, None])
def test_noncausal_readout_requires_sdpa(implementation):
    with pytest.raises(ValueError, match="requires the backbone's sdpa"):
        QwenReadout(fake_backbone(implementation), torch.zeros(255, 4), attention_mode="noncausal_full_attention")


def test_noncausal_readout_rejects_unknown_layer_types():
    backbone = fake_backbone(layer_types=("linear_attention", "sliding_attention"))
    with pytest.raises(ValueError, match="sliding_attention"):
        QwenReadout(backbone, torch.zeros(255, 4), attention_mode="noncausal_full_attention")


class BackboneLoadReachedError(Exception):
    pass


def stub_d3_checkpoint(monkeypatch, tmp_path, attention_mode):
    declared = (
        {"attention_mode": "noncausal_full_attention"}
        if attention_mode == "noncausal_full_attention"
        else {"attention_mode": "prefix_bidir", "prompt_layout": "header-v1"}
    )
    (tmp_path / "decision_config.json").write_text(json.dumps({**D3_SHARED, **declared}))
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.qwen3_5.modeling_qwen3_5",
        SimpleNamespace(Qwen3_5ForConditionalGeneration=object, Qwen3_5Model=object),
    )
    monkeypatch.setattr(qwen, "resolve_checkpoint", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(qwen, "install_transformers_security_fixes", lambda: False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())

    def reached(*args, **kwargs):
        raise BackboneLoadReachedError

    monkeypatch.setattr(qwen, "validate_tokenizer", reached)
    monkeypatch.setattr(qwen, "_strict_load", reached)


def test_packed_noncausal_checkpoint_fails_before_the_backbone_loads(monkeypatch, tmp_path):
    stub_d3_checkpoint(monkeypatch, tmp_path, "noncausal_full_attention")
    adapter = QwenDecisionAdapter("unused", decision_format="d3", packed=True)
    with pytest.raises(ValueError, match="Packed Qwen decisions require prefix_bidir attention"):
        adapter.load("cpu")
    assert adapter._model is None


@pytest.mark.parametrize(
    ("attention_mode", "packed"),
    [("noncausal_full_attention", None), ("noncausal_full_attention", False), ("prefix_bidir", True)],
)
def test_supported_attention_and_packing_reach_checkpoint_validation(monkeypatch, tmp_path, attention_mode, packed):
    stub_d3_checkpoint(monkeypatch, tmp_path, attention_mode)
    adapter = QwenDecisionAdapter("unused", decision_format="d3", packed=packed)
    with pytest.raises(BackboneLoadReachedError):
        adapter.load("cpu")


class TextTokenizer:
    all_special_tokens = ("<|im_start|>", "<|im_end|>")

    def apply_chat_template(self, messages, **kwargs):
        return (
            "".join(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>" for message in messages)
            + "<|im_start|>assistant\n"
        )

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


@pytest.mark.parametrize(("layout", "has_header"), [(None, True), ("header-v1", True), ("plain", False)])
def test_d3_item_rows_render_the_checkpoint_prompt_layout(layout, has_header):
    adapter = QwenDecisionAdapter("unused", decision_format="d3")
    adapter._tokenizer, adapter._codes = TextTokenizer(), ("A", "B")
    if layout is not None:
        adapter._prompt_layout = layout
    questions = parse_questions({"route": {"type": "choice", "criteria": {"returns": None, "billing": None}}})
    (row,) = adapter._item_rows(0, Item(text="arrived damaged"), questions)
    text = "".join(map(chr, row.inputs["input_ids"].tolist()))
    assert ("Questions in this request:" in text) is has_header
    assert text[: row.prefix_length].endswith("State:\narrived damaged")
