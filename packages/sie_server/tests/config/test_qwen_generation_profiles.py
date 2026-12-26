from __future__ import annotations

import json
from pathlib import Path

import yaml
from PIL import Image
from sie_server.config.model import ModelConfig, ResolvedProfile
from sie_server.core.loader import expand_profile_variants, load_model_config
from transformers import Qwen2VLImageProcessorFast

_QWEN35_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "Qwen__Qwen3.5-4B.yaml"
_ADAPTER = "sie_server.adapters.sglang.generation:SGLangGenerationAdapter"
_CUDA13_ADAPTER = "sie_server.adapters.sglang.cuda13:SGLangCuda13Adapter"
_STRICT_THINKING_ADAPTER = "sie_server.adapters.sglang.cuda13:SGLangStrictThinkingAdapter"
_MLX_REPO = "mlx-community/Qwen3.5-4B-4bit"
_QWEN36_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "Qwen__Qwen3.6-27B.yaml"
_QWEN36_35B_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "Qwen__Qwen3.6-35B-A3B.yaml"
_QWEN_IMAGE_MIN_PIXELS = 65536
_QWEN_IMAGE_MAX_PIXELS = 1280 * 28 * 28
_MM_PROCESS_CONFIG_ARGS = [
    "--mm-process-config",
    '{"image":{"min_pixels":65536,"max_pixels":1003520}}',
]


def _qwen35_config() -> ModelConfig:
    return ModelConfig.model_validate(yaml.safe_load(_QWEN35_MODEL_PATH.read_text()))


def _assert_common_generation_shape(profile: ResolvedProfile, *, grammar_backend: str = "outlines") -> None:
    assert profile.compute_precision == "bfloat16"
    assert profile.adapter_path == _ADAPTER
    assert profile.loadtime["served_model_name"] == "Qwen/Qwen3.5-4B"
    assert profile.loadtime["disable_cuda_graph"] is True
    assert profile.loadtime["attention_backend"] == "triton"
    assert profile.loadtime["grammar_backend"] == grammar_backend
    assert profile.loadtime["reasoning_parser"] == "qwen3"
    assert profile.loadtime["tool_call_parser"] == "qwen3_coder"


def test_qwen35_default_resolves_to_measured_a100_shape() -> None:
    config = _qwen35_config()
    default = config.resolve_profile("default")
    assert config.tasks.generate is not None
    assert config.tasks.generate.context_length == 8192
    assert config.max_sequence_length == 8192

    _assert_common_generation_shape(default)
    assert default.max_batch_tokens == 32768
    assert default.kv_budget_tokens == 210944
    assert default.loadtime["mlx_repo"] == _MLX_REPO
    assert default.loadtime["mem_fraction_static"] == 0.85
    assert default.loadtime["speculative"] == {
        "enabled": True,
        "algorithm": "nextn",
        "num_steps": 3,
        "eagle_topk": 1,
        "num_draft_tokens": 4,
    }
    assert default.loadtime["extra_launch_args"] == [
        *_MM_PROCESS_CONFIG_ARGS,
        "--mamba-scheduler-strategy",
        "extra_buffer",
    ]
    assert default.runtime["inter_chunk_timeout_s"] == 15
    assert config.resolve_profile("a100-40gb") == default


def test_qwen35_l4_smoke_preserves_constrained_c1_shape() -> None:
    l4_smoke = _qwen35_config().resolve_profile("l4-smoke")

    _assert_common_generation_shape(l4_smoke)
    assert l4_smoke.max_batch_tokens == 8192
    assert l4_smoke.kv_budget_tokens == 7168
    assert l4_smoke.loadtime["mlx_repo"] == _MLX_REPO
    assert l4_smoke.loadtime["mem_fraction_static"] == 0.90
    assert l4_smoke.loadtime["speculative"]["enabled"] is True
    assert l4_smoke.loadtime["extra_launch_args"] == [
        *_MM_PROCESS_CONFIG_ARGS,
        "--mamba-scheduler-strategy",
        "extra_buffer",
        "--disable-overlap-schedule",
    ]


def test_qwen35_grammar_companion_is_non_speculative_a100() -> None:
    config = _qwen35_config()
    no_spec = config.resolve_profile("no-spec")
    default = config.resolve_profile("default")

    assert config.tasks.generate is not None
    assert config.tasks.generate.grammar_profile == "no-spec"
    _assert_common_generation_shape(no_spec, grammar_backend="xgrammar")
    assert no_spec.max_batch_tokens == 32768
    assert no_spec.kv_budget_tokens == default.kv_budget_tokens == 210944
    assert no_spec.loadtime["mem_fraction_static"] == 0.85
    assert no_spec.loadtime["mlx_repo"] == _MLX_REPO
    own = {"speculative", "grammar_backend"}
    assert {k: v for k, v in no_spec.loadtime.items() if k not in own} == {
        k: v for k, v in default.loadtime.items() if k not in own
    }
    assert no_spec.runtime == dict(default.runtime) | {
        "first_chunk_timeout_s": 180,
        "inter_chunk_timeout_s": 10,
    }
    assert no_spec.loadtime["speculative"] == {"enabled": False}


def test_qwen35_no_admission_variant_inherits_production_default() -> None:
    config = _qwen35_config()
    default = config.resolve_profile("default")
    no_admission = config.resolve_profile("default-no-admission")

    assert no_admission.max_batch_tokens == default.max_batch_tokens
    assert no_admission.kv_budget_tokens == default.kv_budget_tokens
    assert no_admission.loadtime == default.loadtime
    assert no_admission.runtime == default.runtime
    assert no_admission.admission_enabled is False


def test_qwen35_timeout_margin_changes_only_default_family() -> None:
    config = _qwen35_config()

    assert config.resolve_profile("default").runtime["inter_chunk_timeout_s"] == 15
    assert config.resolve_profile("a100-40gb").runtime["inter_chunk_timeout_s"] == 15
    assert config.resolve_profile("default-no-admission").runtime["inter_chunk_timeout_s"] == 15
    assert config.resolve_profile("l4-smoke").runtime["inter_chunk_timeout_s"] == 10
    assert config.resolve_profile("h100").runtime["inter_chunk_timeout_s"] == 10
    assert config.resolve_profile("no-spec").runtime["inter_chunk_timeout_s"] == 10


def test_qwen36_grammar_requests_route_to_no_spec() -> None:
    config = ModelConfig.model_validate(yaml.safe_load(_QWEN36_MODEL_PATH.read_text()))
    default = config.resolve_profile("default")
    h100_fp8 = config.resolve_profile("h100-fp8")
    no_spec = config.resolve_profile("no-spec")

    assert config.tasks.generate is not None
    assert config.tasks.generate.grammar_profile == "no-spec"
    assert config.profiles["h100-fp8"].extends == "no-spec"
    assert default.adapter_path == no_spec.adapter_path == _ADAPTER
    assert h100_fp8.adapter_path == no_spec.adapter_path
    assert h100_fp8.runtime == no_spec.runtime
    assert h100_fp8.loadtime["speculative"] == {"enabled": False}
    assert h100_fp8.loadtime["extra_launch_args"] == [
        *_MM_PROCESS_CONFIG_ARGS,
        "--quantization",
        "fp8",
    ]
    assert default.loadtime["grammar_backend"] == no_spec.loadtime["grammar_backend"] == "xgrammar"
    assert default.loadtime["speculative"] == {
        "enabled": False,
        "algorithm": "nextn",
        "num_steps": 2,
        "eagle_topk": 1,
        "num_draft_tokens": 2,
    }
    assert no_spec.loadtime["speculative"] == {"enabled": False}


def test_qwen36_minimum_tokens_are_limited_to_free_text_profiles() -> None:
    config = ModelConfig.model_validate(yaml.safe_load(_QWEN36_MODEL_PATH.read_text()))
    base_sampling = {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "presence_penalty": 1.5,
    }

    for profile_name in ("default", "h100", "rtx-pro-6000", "batch"):
        assert config.resolve_profile(profile_name).runtime["default_sampling"] == (
            base_sampling | {"min_new_tokens": 10}
        )
    for profile_name in ("no-spec", "h100-fp8"):
        assert config.resolve_profile(profile_name).runtime["default_sampling"] == base_sampling


def test_qwen36_base_profiles_expose_8k_context() -> None:
    config = ModelConfig.model_validate(yaml.safe_load(_QWEN36_MODEL_PATH.read_text()))

    assert config.tasks.generate is not None
    assert config.tasks.generate.context_length == 8192
    assert config.max_sequence_length == 8192
    assert config.resolve_profile("default").kv_budget_tokens == 8192
    assert config.resolve_profile("h100").kv_budget_tokens == 32768
    assert config.resolve_profile("h100-fp8").kv_budget_tokens == 16384
    assert config.resolve_profile("batch").kv_budget_tokens == 32768
    assert config.resolve_profile("no-spec").kv_budget_tokens == 65536


def test_all_qwen_vlm_profiles_pair_pinned_image_bounds() -> None:
    for model_path in (
        _QWEN35_MODEL_PATH,
        _QWEN36_MODEL_PATH,
        _QWEN36_35B_MODEL_PATH,
    ):
        config = ModelConfig.model_validate(yaml.safe_load(model_path.read_text()))
        assert config.inputs.image is True
        for profile_name in config.profiles:
            profile = config.resolve_profile(profile_name)
            if profile.adapter_path not in {_ADAPTER, _CUDA13_ADAPTER, _STRICT_THINKING_ADAPTER}:
                continue
            args = profile.loadtime["extra_launch_args"]
            assert args.count("--mm-process-config") == 1, (model_path.name, profile_name, args)
            index = args.index("--mm-process-config")
            assert json.loads(args[index + 1]) == {
                "image": {
                    # Transformers 4.57.6 only applies the per-call maximum
                    # when the Qwen fast processor receives both bounds.
                    "min_pixels": _QWEN_IMAGE_MIN_PIXELS,
                    "max_pixels": _QWEN_IMAGE_MAX_PIXELS,
                }
            }


def test_qwen36_35b_profiles_compile_compact_json_grammars() -> None:
    # Pretty-printed json_schema replies spent about a quarter of their
    # characters on indentation and neared the output cap on dense screens.
    configs = expand_profile_variants([load_model_config(_QWEN36_35B_MODEL_PATH)])
    variants = {name for name in configs if name.startswith("Qwen/Qwen3.6-35B-A3B")}
    assert {
        "Qwen/Qwen3.6-35B-A3B",
        "Qwen/Qwen3.6-35B-A3B:h100-fp8",
        "Qwen/Qwen3.6-35B-A3B:long-context",
        "Qwen/Qwen3.6-35B-A3B:h100-256k",
    } <= variants
    for name in variants:
        loadtime = configs[name].resolve_profile("default").loadtime
        # sglang 0.5.10.post1 applies the flag on the xgrammar and llguidance
        # backends only.
        assert loadtime["grammar_backend"] == "xgrammar", name
        assert loadtime["extra_launch_args"].count("--constrained-json-disable-any-whitespace") == 1, name


def test_qwen36_native_window_uses_measured_cuda13_eagle_shape() -> None:
    config = ModelConfig.model_validate(yaml.safe_load(_QWEN36_MODEL_PATH.read_text()))
    profile = config.resolve_profile("long-context")

    assert profile.adapter_path == _CUDA13_ADAPTER
    assert profile.loadtime["max_seq_length"] == 262144
    assert profile.loadtime["mem_fraction_static"] == 0.90
    assert "disable_cuda_graph" not in profile.loadtime
    assert profile.loadtime["speculative"] == {
        "enabled": True,
        "algorithm": "eagle",
        "num_steps": 3,
        "eagle_topk": 1,
        "num_draft_tokens": 4,
    }
    assert profile.loadtime["extra_launch_args"] == [
        *_MM_PROCESS_CONFIG_ARGS,
        "--quantization",
        "fp8",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--page-size",
        "64",
    ]


def test_qwen36_thinking_native_window_uses_measured_cuda13_shape() -> None:
    config = ModelConfig.model_validate(yaml.safe_load(_QWEN36_MODEL_PATH.read_text()))
    profile = config.resolve_profile("long-context-thinking")

    assert profile.adapter_path == _STRICT_THINKING_ADAPTER
    assert profile.max_batch_tokens == 262144
    assert profile.kv_budget_tokens == 262144
    assert profile.loadtime["max_seq_length"] == 262144
    assert profile.loadtime["mem_fraction_static"] == 0.95
    assert "disable_cuda_graph" not in profile.loadtime
    assert profile.loadtime["speculative"] == {"enabled": False}
    assert profile.loadtime["extra_launch_args"] == [
        *_MM_PROCESS_CONFIG_ARGS,
        "--quantization",
        "fp8",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--page-size",
        "64",
    ]


def test_qwen36_native_window_grammar_twins_preserve_launch_shape_and_mode() -> None:
    config = ModelConfig.model_validate(yaml.safe_load(_QWEN36_MODEL_PATH.read_text()))

    for source_name, fallback_name, thinking in (
        ("long-context", "long-context-no-spec", False),
        ("h100-256k", "long-context-no-spec", False),
        ("long-context-thinking", "long-context-thinking-no-spec", True),
        ("h100-256k-thinking", "long-context-thinking-no-spec", True),
        ("thinking", "long-context-thinking-no-spec", True),
    ):
        source = config.resolve_profile(source_name)
        fallback = config.resolve_profile(fallback_name)
        assert source.grammar_profile == fallback_name
        assert fallback.grammar_profile is None
        assert source.adapter_path == fallback.adapter_path
        assert source.compute_precision == fallback.compute_precision
        assert source.max_batch_tokens == fallback.max_batch_tokens
        assert source.loadtime | {"speculative": None} == fallback.loadtime | {"speculative": None}
        assert source.loadtime["speculative"]["enabled"] is (not thinking)
        assert fallback.loadtime["speculative"] == {"enabled": False}
        assert source.chat_template_kwargs == fallback.chat_template_kwargs
        effective_mode = source.chat_template_kwargs or config.tasks.generate.chat_template_kwargs
        assert effective_mode == {"enable_thinking": thinking}


def test_qwen_fast_processor_applies_paired_image_bounds() -> None:
    processor = Qwen2VLImageProcessorFast(
        size={"shortest_edge": _QWEN_IMAGE_MIN_PIXELS, "longest_edge": 16777216},
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
    )

    result = processor(
        images=Image.new("RGB", (2048, 2048), (255, 0, 0)),
        return_tensors="pt",
        min_pixels=_QWEN_IMAGE_MIN_PIXELS,
        max_pixels=_QWEN_IMAGE_MAX_PIXELS,
    )

    assert result["image_grid_thw"].tolist() == [[1, 62, 62]]
    assert result["image_grid_thw"].prod().item() // (2**2) <= 1280
