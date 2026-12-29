"""ATH-MaaS/OvisOCR3 catalog pin, generation contract and bundle routing."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from sie_sdk.bundle_utils import match_bundle_models
from sie_server.adapters.sglang_vision_extract.adapter import SGLangVisionExtractAdapter
from sie_server.core.loader import load_adapter, load_model_config, validate_pinned_revision

_SERVER = Path(__file__).resolve().parents[2]
_MODELS = _SERVER / "models"
_BUNDLES = _SERVER / "bundles"
_MODEL = "ATH-MaaS/OvisOCR3"
_REVISION = "5836ee09721235682afe7229595b688e7ba750bb"
_CONFIG = _MODELS / "ATH-MaaS__OvisOCR3.yaml"
_SGLANG_ADAPTER = "sie_server.adapters.sglang_vision_extract.adapter:SGLangVisionExtractAdapter"
_MAX_NEW_TOKENS = 16384
_CONCURRENCY = 128
_CONTEXT = 32768
_PAGE_PIXELS = {"min_pixels": 200704, "max_pixels": 8294400}
_LAUNCH_ARGS = [
    "--disable-radix-cache",
    "--mm-process-config",
    '{"image":{"min_pixels":200704,"max_pixels":8294400}}',
]
_LABELS = {"markdown": "markdown", "structured": "structured", "layout": "layout", "plain_ocr": "text"}
_TASKS = tuple(_LABELS)
_PROMPT_TOKENS = 130


def test_catalog_pins_checkpoint_and_card_generation() -> None:
    config = yaml.safe_load(_CONFIG.read_text())
    assert config["sie_id"] == config["hf_id"] == _MODEL
    assert config["hf_revision"] == _REVISION
    assert config["license"] == "apache-2.0"
    assert config["inputs"] == {"text": False, "image": True, "audio": False, "video": False}
    assert config["tasks"] == {"encode": None, "score": None, "extract": {}}
    assert config["max_sequence_length"] == _CONTEXT
    assert list(config["profiles"]) == ["default"]
    default = config["profiles"]["default"]
    assert default["adapter_path"] == _SGLANG_ADAPTER
    assert default["compute_precision"] == "bfloat16"
    loadtime = default["adapter_options"]["loadtime"]
    assert loadtime["trust_remote_code"] is False
    assert loadtime["served_model_name"] == _MODEL
    assert loadtime["mem_fraction_static"] == 0.70
    assert loadtime["max_concurrent_requests"] == _CONCURRENCY
    assert loadtime["attention_backend"] == "flashinfer"
    assert loadtime["meter_pages"] is True
    assert loadtime["max_new_tokens"] == _MAX_NEW_TOKENS
    assert loadtime["temperature"] == 0.0
    assert loadtime["top_p"] == 1.0
    assert loadtime["chat_template_kwargs"] == {"enable_thinking": False}
    assert loadtime["default_task"] == "markdown"
    assert tuple(loadtime["task_prompts"]) == _TASKS
    assert all(isinstance(prompt, str) and prompt.strip() for prompt in loadtime["task_prompts"].values())
    assert loadtime["extra_launch_args"] == _LAUNCH_ARGS
    assert "output_postprocess" not in loadtime
    assert default["adapter_options"]["runtime"] == {"max_new_tokens": _MAX_NEW_TOKENS, "num_beams": 1}


def test_loader_builds_pinned_sglang_default(monkeypatch: pytest.MonkeyPatch) -> None:
    engine_load = Mock()
    monkeypatch.setattr(SGLangVisionExtractAdapter, "load", engine_load)
    config = load_model_config(_CONFIG)
    validate_pinned_revision(config)
    adapter = load_adapter(config, _MODELS, device="cuda:0")
    assert isinstance(adapter, SGLangVisionExtractAdapter)
    assert adapter._revision == _REVISION
    assert adapter._max_seq_length == _CONTEXT
    assert adapter._max_new_tokens == _MAX_NEW_TOKENS
    assert (adapter._temperature, adapter._top_p) == (0.0, 1.0)
    assert adapter._trust_remote_code is False
    assert adapter._chat_template_kwargs == {"enable_thinking": False}
    assert adapter._meter_pages is True
    assert adapter.max_concurrent_dispatch() == _CONCURRENCY
    assert adapter._extra_launch_args == _LAUNCH_ARGS
    markdown_prompt = adapter._task_prompts["markdown"]
    assert adapter._resolve_prompt_and_label(None, {}) == (markdown_prompt, "markdown")
    for task, expected_label in _LABELS.items():
        prompt, label = adapter._resolve_prompt_and_label(None, {"task": task})
        assert prompt == adapter._task_prompts[task]
        assert label == expected_label
    with pytest.raises(ValueError, match="must be one of"):
        adapter._resolve_prompt_and_label(None, {"task": "cross_page"})
    engine_load.assert_not_called()


def test_a_full_size_page_and_its_output_fit_the_sequence_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SGLangVisionExtractAdapter, "load", Mock())
    config = load_model_config(_CONFIG)
    adapter = load_adapter(config, _MODELS, device="cuda:0")
    assert isinstance(adapter, SGLangVisionExtractAdapter)
    args = adapter._extra_launch_args
    assert args.count("--mm-process-config") == 1
    assert json.loads(args[args.index("--mm-process-config") + 1]) == {"image": _PAGE_PIXELS}
    assert adapter.image_token_budget == 8100
    assert adapter.image_token_budget + adapter._max_new_tokens + _PROMPT_TOKENS <= config.max_sequence_length


def test_default_routes_to_sglang_vision_extract_bundle_only() -> None:
    for bundle in sorted(_BUNDLES.glob("*.yaml")):
        expected = bundle.name == "sglang-vision-extract.yaml"
        assert (_MODEL in match_bundle_models(bundle, _MODELS)) == expected, bundle.name
