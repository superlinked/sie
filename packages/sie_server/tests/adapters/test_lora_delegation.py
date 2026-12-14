"""The runtime-LoRA adapters forward their LoRA hooks through one delegation class."""

from __future__ import annotations

import pytest
from sie_server.adapters._lora_delegation import LoraRuntimeDelegation
from sie_server.adapters.cross_encoder.runtime_lora import CrossEncoderLoraAdapter
from sie_server.adapters.decision_lora.adapter import DecisionLoraAdapter
from sie_server.adapters.gliner2.entity_lora import GLiNER2EntityLoraAdapter

HOOKS = (
    "supports_lora",
    "supports_hot_lora_reload",
    "lora_runtime_config",
    "fetch_lora",
    "discard_lora_source",
    "load_lora",
    "unload_lora",
    "set_active_lora",
)


@pytest.mark.parametrize("adapter", [CrossEncoderLoraAdapter, DecisionLoraAdapter, GLiNER2EntityLoraAdapter])
@pytest.mark.parametrize("hook", HOOKS)
def test_each_lora_hook_comes_from_the_one_delegation(adapter: type, hook: str) -> None:
    assert getattr(adapter, hook) is getattr(LoraRuntimeDelegation, hook)
