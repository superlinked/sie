from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

from sie_server.adapters._generation_base import resolve_reasoning_format, thinking_blocks_must_be_hidden
from sie_server.core.grammar_routing import resolve_grammar_serving_model
from sie_server.core.loader import expand_profile_variants, load_model_config
from sie_server.core.reasoning_effort import apply_reasoning_effort
from sie_server.processors.tool_call_parser import tool_call_format_for_parser

_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "Qwen__Qwen4-35B-A3B-FP8.yaml"
_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
_ADAPTER = "sie_server.adapters.sglang.qwen4:SGLangQwen4Adapter"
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
    assert set(config.profiles) == {
        "default",
        "thinking",
        "h100-256k-batch",
        "h100-256k-batch-no-spec",
        "h100-256k",
        "h100-256k-no-spec",
    }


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
    # One image reads at up to 3,211,264 pixels; two or more keep 1,003,520 each.
    assert loadtime["extra_env"] == {"SIE_SGLANG_SINGLE_IMAGE_MAX_PIXELS": "3211264"}
    assert ("--mm-process-config", '{"image":{"min_pixels":65536,"max_pixels":1003520}}') in _arg_pairs(
        loadtime["extra_launch_args"]
    )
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


def test_qwen4_h100_batch_profile_opens_the_256k_window_on_the_bare_launch_shape() -> None:
    config = load_model_config(_MODEL_PATH)
    variants = expand_profile_variants([config])
    default = config.resolve_profile("default").loadtime

    # Same profile names as Qwen3.8-27B-FP8, so swapping the model id keeps the suffix.
    for name in ("h100-256k-batch", "h100-256k-batch-no-spec"):
        batch = variants[f"{_MODEL_ID}:{name}"]
        assert batch.tasks.generate is not None
        assert batch.tasks.generate.context_length == batch.max_sequence_length == 262144
        assert batch.tasks.generate.max_output_tokens == 32768
    # The bare model keeps the 8K contract.
    assert variants[_MODEL_ID].max_sequence_length == 8192

    profile = config.resolve_profile("h100-256k-batch")
    assert profile.adapter_path == _ADAPTER
    assert profile.kv_budget_tokens == profile.max_batch_tokens == 262144
    loadtime = profile.loadtime
    assert loadtime["max_seq_length"] == 262144
    # Measured headroom: 0.85 left 1.8 GiB free at the 8-request peak on H100 80GB.
    assert loadtime["mem_fraction_static"] == 0.80
    assert loadtime["speculative"] == {"enabled": False}
    for key in ("served_model_name", "grammar_backend", "reasoning_parser", "tool_call_parser", "extra_env"):
        assert loadtime[key] == default[key], key
    args = loadtime["extra_launch_args"]
    # The bare route's launch arguments, plus 32K prefill chunks and 32 graphed decode slots.
    assert args[: len(default["extra_launch_args"])] == default["extra_launch_args"]
    assert {
        ("--chunked-prefill-size", "32768"),
        ("--max-prefill-tokens", "32768"),
        ("--max-running-requests", "32"),
        ("--cuda-graph-max-bs-decode", "32"),
    } <= _arg_pairs(args)
    assert profile.runtime["default_sampling"] == config.resolve_profile("default").runtime["default_sampling"]


def test_qwen4_h100_batch_grammar_requests_stay_on_the_batch_launch() -> None:
    config = load_model_config(_MODEL_PATH)
    batch = config.resolve_profile("h100-256k-batch")
    twin = config.resolve_profile("h100-256k-batch-no-spec")

    # The Qwen3.8-27B-FP8 pair: the batch lane names its identical no-spec twin.
    assert batch.grammar_profile == "h100-256k-batch-no-spec"
    assert twin.grammar_profile is None
    assert twin.loadtime == batch.loadtime
    assert twin.runtime == batch.runtime
    assert twin.adapter_path == batch.adapter_path
    assert twin.max_batch_tokens == batch.max_batch_tokens
    assert twin.kv_budget_tokens == batch.kv_budget_tokens

    registry = _ConfigRegistry()
    assert (
        resolve_grammar_serving_model(registry, f"{_MODEL_ID}:h100-256k-batch")
        == f"{_MODEL_ID}:h100-256k-batch-no-spec"
    )
    assert (
        resolve_grammar_serving_model(registry, f"{_MODEL_ID}:h100-256k-batch-no-spec")
        == f"{_MODEL_ID}:h100-256k-batch-no-spec"
    )


def test_qwen4_h100_mtp_profile_is_the_qwen38_single_admission_shape_with_float32_state() -> None:
    config = load_model_config(_MODEL_PATH)
    variants = expand_profile_variants([config])
    default = config.resolve_profile("default").loadtime
    profile = config.resolve_profile("h100-256k")

    for name in ("h100-256k", "h100-256k-no-spec"):
        variant = variants[f"{_MODEL_ID}:{name}"]
        assert variant.tasks.generate is not None
        assert variant.tasks.generate.context_length == variant.max_sequence_length == 262144
        assert variant.tasks.generate.max_output_tokens == 32768
        assert variant.tasks.generate.chat_template_kwargs == {"enable_thinking": False}

    assert profile.adapter_path == _ADAPTER
    assert profile.kv_budget_tokens == profile.max_batch_tokens == 262144
    loadtime = profile.loadtime
    assert loadtime["max_seq_length"] == 262144
    assert loadtime["mem_fraction_static"] == 0.80
    # In-checkpoint MTP, the same draft shape as Qwen3.8-27B-FP8's h100-256k.
    assert loadtime["speculative"] == {
        "enabled": True,
        "algorithm": "eagle",
        "num_steps": 3,
        "eagle_topk": 1,
        "num_draft_tokens": 4,
    }
    for key in ("served_model_name", "grammar_backend", "reasoning_parser", "tool_call_parser", "extra_env"):
        assert loadtime[key] == default[key], key
    args = loadtime["extra_launch_args"]
    pairs = _arg_pairs(args)
    # On SM90 the engine's FlashInfer speculative-verify kernel needs a float32
    # linear-attention state; bfloat16 fails at startup.
    assert args.count("--mamba-ssm-dtype") == 1
    assert ("--mamba-ssm-dtype", "float32") in pairs
    assert set(_RECIPE_ARGS) - {("--mamba-ssm-dtype", "bfloat16")} <= pairs
    assert "--disable-overlap-schedule" in args
    assert {
        ("--mamba-radix-cache-strategy", "extra_buffer"),
        ("--page-size", "64"),
        ("--chunked-prefill-size", "32768"),
        ("--max-prefill-tokens", "32768"),
        ("--max-running-requests", "1"),
        ("--cuda-graph-max-bs-decode", "1"),
    } <= pairs
    assert profile.runtime["default_sampling"] == config.resolve_profile("default").runtime["default_sampling"]


def test_qwen4_h100_mtp_profile_routes_grammar_to_its_exact_no_spec_twin() -> None:
    config = load_model_config(_MODEL_PATH)
    source = config.resolve_profile("h100-256k")
    fallback = config.resolve_profile("h100-256k-no-spec")

    assert source.grammar_profile == "h100-256k-no-spec"
    assert fallback.grammar_profile is None
    assert fallback.loadtime["speculative"] == {"enabled": False}
    assert source.loadtime | {"speculative": None} == fallback.loadtime | {"speculative": None}
    assert fallback.runtime == source.runtime
    assert fallback.adapter_path == source.adapter_path
    assert fallback.max_batch_tokens == source.max_batch_tokens
    assert fallback.kv_budget_tokens == source.kv_budget_tokens

    registry = _ConfigRegistry()
    assert resolve_grammar_serving_model(registry, f"{_MODEL_ID}:h100-256k") == f"{_MODEL_ID}:h100-256k-no-spec"
    assert resolve_grammar_serving_model(registry, f"{_MODEL_ID}:h100-256k-no-spec") == f"{_MODEL_ID}:h100-256k-no-spec"


def test_qwen4_existing_routes_keep_the_bfloat16_state_and_no_speculation() -> None:
    config = load_model_config(_MODEL_PATH)

    for name in ("default", "thinking", "h100-256k-batch", "h100-256k-batch-no-spec"):
        loadtime = config.resolve_profile(name).loadtime
        assert loadtime["speculative"] == {"enabled": False}, name
        assert ("--mamba-ssm-dtype", "bfloat16") in _arg_pairs(loadtime["extra_launch_args"]), name


class _ConfigRegistry:
    def __init__(self) -> None:
        self._configs = expand_profile_variants([load_model_config(_MODEL_PATH)])

    def has_model(self, name: str) -> bool:
        return name in self._configs

    def get_config(self, name: str) -> Any:
        return self._configs[name]
