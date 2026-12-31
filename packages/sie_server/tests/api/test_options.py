"""HTTP runtime-option error contract shared by local inference endpoints."""

from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from sie_server.api.options import resolve_runtime_options
from sie_server.config.model import ModelConfig


@pytest.fixture
def model_config() -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "sie_id": "test/lora-embedder",
            "hf_id": "test/lora-embedder",
            "inputs": {"text": True},
            "tasks": {"encode": {"dense": {"dim": 8}}},
            "profiles": {
                "default": {
                    "max_batch_tokens": 8192,
                    "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter",
                    "adapter_options": {"loadtime": {"lora_paths": {"legal": "org/legal-lora"}}},
                },
            },
        }
    )


@pytest.mark.parametrize("key", ["lora", "lora_id", "lora_adapter"])
def test_undeclared_lora_matches_the_gateway_refusal(model_config: ModelConfig, key: str) -> None:
    span = Mock()
    with pytest.raises(HTTPException) as refused:
        resolve_runtime_options(model_config, {key: "org/undeclared"}, span)

    assert refused.value.status_code == 400
    assert refused.value.detail["code"] == "INVALID_REQUEST"
    assert "org/undeclared" not in refused.value.detail["message"]
    span.set_attribute.assert_called_once_with("error", "undeclared_lora")


def test_declared_lora_still_resolves(model_config: ModelConfig) -> None:
    assert resolve_runtime_options(model_config, {"lora": "legal"}, Mock())["lora"] == "legal"


@pytest.mark.parametrize(
    "options",
    [
        {"profile": "missing"},
        {"overflow_policy": "missing"},
        {"lora": False},
        {"lora": "legal", "lora_id": "org/other"},
    ],
)
def test_other_invalid_options_keep_their_existing_code(model_config: ModelConfig, options: dict) -> None:
    with pytest.raises(HTTPException) as refused:
        resolve_runtime_options(model_config, options, Mock())

    assert refused.value.status_code == 400
    assert refused.value.detail["code"] == "INVALID_INPUT"
