from __future__ import annotations

from itertools import pairwise
from pathlib import Path

from sie_server.adapters._generation_base import resolve_reasoning_format, thinking_blocks_must_be_hidden
from sie_server.core.loader import expand_profile_variants, load_model_config
from sie_server.core.reasoning_effort import apply_reasoning_effort
from sie_server.processors.tool_call_parser import tool_call_format_for_parser

_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "Qwen__Qwen4-35B-A3B-FP8.yaml"
_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
_ADAPTER = "sie_server.adapters.sglang.cuda13:SGLangCuda13Adapter"
# The upstream SGLang Qwen4 recipe's linear-attention, indexer and Mamba-state settings.
_RECIPE_ARGS = (
    ("--qsa-indexer-dtype", "fp8_e4m3"),
    ("--linear-attn-prefill-backend", "flashinfer"),
    ("--linear-attn-decode-backend", "flashinfer"),
    ("--mamba-ssm-dtype", "bfloat16"),
)


def _arg_pairs(args: list[str]) -> set[tuple[str, str]]:
    return set(pairwise(args))


def test_qwen4_uses_the_pinned_official_fp8_checkpoint() -> None:
    config = load_model_config(_MODEL_PATH)

    assert config.sie_id == config.hf_id == _MODEL_ID
    assert config.hf_revision == _REVISION
    assert config.inputs.model_dump() == {
        "text": True,
        "document": False,
        "image": True,
        "audio": False,
        "video": False,
    }
    assert config.tasks.generate is not None
    assert config.tasks.generate.context_length == config.max_sequence_length == 8192
    assert config.tasks.generate.max_output_tokens == 4096
    assert config.tasks.generate.chat_template_kwargs == {"enable_thinking": False}
    assert config.tasks.generate.capabilities.tools is True
    assert set(config.profiles) == {"default", "thinking"}


def test_qwen4_default_is_a_non_speculative_route_on_the_upstream_recipe() -> None:
    default = load_model_config(_MODEL_PATH).resolve_profile("default")

    assert default.adapter_path == _ADAPTER
    assert default.kv_budget_tokens == 8192
    loadtime = default.loadtime
    assert loadtime["served_model_name"] == _MODEL_ID
    assert loadtime["reasoning_parser"] == "qwen4"
    assert loadtime["tool_call_parser"] == "qwen4"
    assert loadtime["speculative"] == {"enabled": False}
    # The checkpoint is already FP8; SGLang reads its quantization_config.
    assert "--quantization" not in loadtime["extra_launch_args"]
    # The SGLang adapter's existing trust_remote_code default covers the custom tokenizer.
    assert "trust_remote_code" not in loadtime
    assert set(_RECIPE_ARGS) <= _arg_pairs(loadtime["extra_launch_args"])
    assert default.runtime["default_sampling"] == {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "presence_penalty": 1.5,
    }


def test_qwen4_parsers_map_to_think_blocks_and_qwen_xml_tool_calls() -> None:
    config = load_model_config(_MODEL_PATH)

    assert resolve_reasoning_format(config) == "qwen4"
    assert tool_call_format_for_parser(config.resolve_profile("default").loadtime["tool_call_parser"]) == "qwen_xml"


def test_qwen4_thinking_variant_shares_the_launch_and_declares_its_effort_levels() -> None:
    config = load_model_config(_MODEL_PATH)
    variants = expand_profile_variants([config])
    bare = variants[_MODEL_ID]
    thinking = variants[f"{_MODEL_ID}:thinking"]

    assert thinking.resolve_profile("default").loadtime == config.resolve_profile("default").loadtime
    assert thinking.tasks.generate is not None
    assert thinking.tasks.generate.chat_template_kwargs == {"enable_thinking": True}
    assert thinking.resolve_profile("default").runtime["default_sampling"] == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
    }
    # Reasoning stays private unless a caller asks for it, on both routes.
    assert thinking_blocks_must_be_hidden(bare)
    assert thinking_blocks_must_be_hidden(thinking)

    declaration = thinking.reasoning_effort_for("default")
    assert declaration is not None
    assert declaration.default == "high"
    assert declaration.accepted == ("low", "high", "xhigh")
    for value in declaration.accepted:
        applied = apply_reasoning_effort(thinking, value, model=thinking.sie_id)
        assert applied is not None
        assert applied.chat_template_kwargs == {"reasoning_effort": value}
    assert bare.reasoning_effort_for("default") is None
