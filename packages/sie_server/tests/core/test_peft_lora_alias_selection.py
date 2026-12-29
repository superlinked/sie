"""Profile selection must reach ordinary PEFT adapters as a loaded source ID."""

from unittest.mock import MagicMock

import pytest
from sie_server.adapters.peft_lora_mixin import PEFTLoRAMixin
from sie_server.adapters.sglang._lora import SGLangLoraManager
from sie_server.config.model import ModelConfig
from sie_server.core.runtime_options import (
    InvalidLoraOptionError,
    UndeclaredLoraError,
    merge_runtime_options,
    merge_runtime_options_with_profile,
    resolve_peft_lora_options,
)
from sie_server.core.worker.types import LoraLoadFailedError


def _config(*, pinned: bool = False) -> ModelConfig:
    legal = {"id": "org/legal-lora", "revision": "a" * 40} if pinned else "org/legal-lora"
    return ModelConfig.model_validate(
        {
            "sie_id": "test/model",
            "hf_id": "test/model",
            "tasks": {"encode": {"dense": {"dim": 8}}},
            "profiles": {
                "default": {"max_batch_tokens": 8192, "adapter_path": "test:Adapter"},
                "legal": {
                    "extends": "default",
                    "adapter_options": {
                        "loadtime": {"lora_paths": {"custom": legal}},
                        "runtime": {"lora_adapter": "custom"},
                    },
                },
                "medical": {
                    "extends": "default",
                    "adapter_options": {"loadtime": {"lora_paths": {"custom": "org/medical-lora"}}},
                },
            },
        }
    )


def _merge_peft(config, request_options, adapter=None):
    options, profile = merge_runtime_options_with_profile(config, request_options)
    resolve_peft_lora_options(options, profile, request_options, lambda: adapter or PEFTLoRAMixin())
    return options


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize(
    "selection",
    [{}, {"lora_adapter": "custom"}, {"lora": "custom"}, {"lora_id": "org/legal-lora"}],
)
def test_served_name_selects_loaded_peft_adapter(pinned, selection):
    adapter = PEFTLoRAMixin()
    adapter._ensure_lora_tracking()
    adapter._loaded_loras.add("org/legal-lora")
    model = MagicMock()
    adapter._peft_model = model

    options = _merge_peft(_config(pinned=pinned), {"profile": "legal", **selection}, adapter)
    adapter.set_active_lora(options["lora"])
    model.set_adapter.assert_called_once_with(adapter._peft_adapter_name("org/legal-lora"))

    base = _merge_peft(_config(pinned=pinned), {"profile": "legal", "lora_adapter": None}, adapter)
    adapter.set_active_lora(base["lora"])
    model.disable_adapter_layers.assert_called_once()


def test_alias_resolution_uses_only_the_selected_profile():
    config = _config()
    assert _merge_peft(config, {"profile": "legal", "lora": "custom"})["lora"] == "org/legal-lora"
    assert _merge_peft(config, {"profile": "medical", "lora": "custom"})["lora"] == "org/medical-lora"
    with pytest.raises(UndeclaredLoraError):
        merge_runtime_options(config, {"profile": "medical", "lora": "org/legal-lora"})
    with pytest.raises(UndeclaredLoraError):
        merge_runtime_options(config, {"profile": "legal", "lora_id": "custom"})
    with pytest.raises(UndeclaredLoraError):
        merge_runtime_options(config, {"lora": "custom"})


def test_ambiguous_alias_does_not_select_a_different_declared_source():
    data = _config().model_dump()
    options = data["profiles"]["legal"]["adapter_options"]
    options["loadtime"]["lora_paths"]["org/legal-lora"] = "org/other"
    config = ModelConfig.model_validate(data)
    with pytest.raises(InvalidLoraOptionError, match="ambiguous"):
        merge_runtime_options(config, {"profile": "legal", "lora_adapter": "org/legal-lora"})
    assert merge_runtime_options(config, {"profile": "legal", "lora_id": "org/legal-lora"})["lora"] == "org/legal-lora"


def test_served_name_remains_unchanged_for_non_peft_runtime():
    manager = SGLangLoraManager(
        {"custom": "org/legal-lora"},
        preload=None,
        revisions=None,
        max_rank=None,
        target_modules=None,
        max_per_batch=1,
        server_url=lambda: None,
    )
    request_options = {"profile": "legal", "lora_adapter": "custom"}
    options, profile = merge_runtime_options_with_profile(_config(), request_options)
    resolve_peft_lora_options(options, profile, request_options, lambda: manager)
    assert options["lora"] == "custom"
    assert manager.engine_name(options["lora"]) == manager.engine_name("custom") == "custom"


def test_evicted_adapter_does_not_fall_back_to_unresolved_selector():
    request_options = {"profile": "legal", "lora_adapter": "custom"}
    options, profile = merge_runtime_options_with_profile(_config(), request_options)
    with pytest.raises(KeyError):
        resolve_peft_lora_options(options, profile, request_options, MagicMock(side_effect=KeyError))


def test_terminal_error_uses_explicit_alias_without_revealing_source():
    failure = LoraLoadFailedError("org/legal-lora", model="test/model", reason="invalid configuration")
    assert failure.describe({"profile": "legal", "lora_adapter": "custom"}).startswith("LoRA 'custom'")
    assert failure.describe({"profile": "legal"}).startswith("The LoRA adapter of profile 'legal'")
    assert "org/legal-lora" not in failure.describe({"profile": "legal"})
