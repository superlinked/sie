"""Every shipped model config names the licence of its weights."""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sie_server.config.equivalence import model_contract_digest
from sie_server.config.model import ModelConfig
from sie_server.core.loader import load_model_config
from sie_server.core.model_loader import ModelLoader
from sie_server.core.postprocessor_registry import PostprocessorRegistry
from sie_server.core.preprocessor_registry import PreprocessorRegistry
from sie_server.core.registry import _model_configs_semantically_equal

_REPO_ROOT = Path(__file__).resolve().parents[4]
_MODELS_DIR = _REPO_ROOT / "packages" / "sie_server" / "models"
_DOC = _REPO_ROOT / "docs" / "model-licences.md"


def _config(licence: str | None) -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "sie_id": "acme/model",
            "license": licence,
            "hf_id": "acme/model",
            "tasks": {"encode": {"dense": {"dim": 8}}},
            "profiles": {"default": {"adapter_path": "module:Adapter", "max_batch_tokens": 8}},
        }
    )


@pytest.fixture(scope="module")
def shipped() -> list[ModelConfig]:
    return [load_model_config(path) for path in sorted(_MODELS_DIR.glob("*.yaml"))]


def test_every_shipped_config_has_a_licence(shipped: list[ModelConfig]) -> None:
    assert shipped
    assert [config.sie_id for config in shipped if config.license is None] == []


def test_docs_list_the_non_commercial_and_unknown_models(shipped: list[ModelConfig]) -> None:
    listed = set(re.findall(r"^\| `([^`]+)` \| `([^`]+)` \|", _DOC.read_text(encoding="utf-8"), re.MULTILINE))
    expected = {
        (config.sie_id, config.license)
        for config in shipped
        if config.has_non_commercial_license or config.license == "unknown"
    }
    assert listed == expected


@pytest.mark.parametrize(
    ("licence", "non_commercial"),
    [
        ("cc-by-nc-4.0", True),
        ("CC-BY-NC-SA-4.0", True),
        ("customized-nscl-v1", True),
        ("cc-by-4.0", False),
        ("cc-by-sa-4.0", False),
        ("apache-2.0", False),
        (" CC-BY-NC-4.0 ", True),
        ("unknown", False),
        (None, False),
    ],
)
def test_non_commercial_model_logs_one_warning_on_load(
    licence: str | None, non_commercial: bool, caplog: pytest.LogCaptureFixture
) -> None:
    adapter = MagicMock()
    adapter.get_preprocessor.return_value = None
    adapter.get_postprocessors.return_value = None
    adapter.memory_footprint.return_value = 0
    with ThreadPoolExecutor(max_workers=1) as cpu_pool:
        loader = ModelLoader(
            preprocessor_registry=PreprocessorRegistry(),
            postprocessor_registry=PostprocessorRegistry(cpu_pool),
            all_configs={},
        )
        with caplog.at_level(logging.WARNING, logger="sie_server.core.model_loader"):
            loader._finish_load("acme/model", "cpu", adapter, _config(licence))
        loader._load_executor.shutdown(wait=True)

    warnings = [record.getMessage() for record in caplog.records if "non-commercial" in record.getMessage()]
    assert len(warnings) == int(non_commercial)
    if non_commercial:
        assert "acme/model" in warnings[0]
        assert str(licence) in warnings[0]


def test_licence_does_not_change_serving_identity() -> None:
    assert model_contract_digest(_config(None)) == model_contract_digest(_config("mit"))
    assert _model_configs_semantically_equal(_config(None), _config("mit"))
