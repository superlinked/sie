"""Profile selection must reach ordinary PEFT adapters as a loaded source ID."""

from unittest.mock import MagicMock

import pytest
from sie_server.adapters.peft_lora_mixin import PEFTLoRAMixin
from sie_server.adapters.sglang._lora import SGLangLoraManager
from sie_server.config.model import ModelConfig
from sie_server.core.runtime_options import InvalidLoraOptionError, UndeclaredLoraError, merge_runtime_options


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

    options = merge_runtime_options(_config(pinned=pinned), {"profile": "legal", **selection})
    adapter.set_active_lora(options["lora"])
    model.set_adapter.assert_called_once_with(adapter._peft_adapter_name("org/legal-lora"))

    base = merge_runtime_options(_config(pinned=pinned), {"profile": "legal", "lora_adapter": None})
    adapter.set_active_lora(base["lora"])
    model.disable_adapter_layers.assert_called_once()


def test_alias_resolution_uses_only_the_selected_profile():
    config = _config()
    assert merge_runtime_options(config, {"profile": "legal", "lora": "custom"})["lora"] == "org/legal-lora"
    assert merge_runtime_options(config, {"profile": "medical", "lora": "custom"})["lora"] == "org/medical-lora"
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


def test_resolved_source_still_selects_the_same_sglang_engine_adapter():
    manager = SGLangLoraManager(
        {"custom": "org/legal-lora"},
        preload=None,
        revisions=None,
        max_rank=None,
        target_modules=None,
        max_per_batch=1,
        server_url=lambda: None,
    )
    options = merge_runtime_options(_config(), {"profile": "legal", "lora_adapter": "custom"})
    assert manager.engine_name(options["lora"]) == manager.engine_name("custom") == "custom"
