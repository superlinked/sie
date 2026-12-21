"""Tests for LoRA support functionality.

Tests cover:
1. LoadedModel and LoadedLora dataclasses
2. LRU eviction for LoRAs
3. PEFTLoRAMixin methods
4. Registry LoRA management
5. Worker per-LoRA batching (covered in test_worker.py)
6. Honest capability + typed rejection for adapters whose forward cannot
   honor a LoRA (bert_flash, nomic_flash — LoRA capability audit)
7. Staging-side target_modules validation (audit §3 negative control)
8. Refusal of LoRAs that train biases (per-request isolation)
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi import HTTPException
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from safetensors.torch import load_file, save_file
from sie_server.adapters import peft_lora_mixin
from sie_server.adapters.base import ModelAdapter, ModelCapabilities, ModelDims
from sie_server.adapters.bert_flash import BertFlashAdapter
from sie_server.adapters.nomic_flash import NomicFlashAdapter
from sie_server.adapters.peft_lora_mixin import (
    PEFTLoRAMixin,
    validate_lora_has_effect,
    validate_lora_target_modules,
)
from sie_server.adapters.pytorch_embedding.adapter import PyTorchEmbeddingAdapter
from sie_server.adapters.sglang.embedding import SGLangEmbeddingAdapter
from sie_server.api.helpers import ModelStateChecker
from sie_server.config.model import AdapterOptions, EmbeddingDim, EncodeTask, ModelConfig, ProfileConfig, Tasks
from sie_server.core.inference_output import EncodeOutput
from sie_server.core.load_errors import permanent_lora_failure
from sie_server.core.model_loader import DEFAULT_MAX_LORAS, LoadedLora, LoadedModel, ModelLoader
from sie_server.core.prepared import make_text_item
from sie_server.core.registry import ModelRegistry
from sie_server.core.worker import ModelWorker, WorkerConfig
from sie_server.types.inputs import InvalidInputError, Item
from sie_server.types.responses import ErrorCode
from torch import nn

# =============================================================================
# LoadedLora Tests
# =============================================================================


class TestLoadedLora:
    """Tests for LoadedLora dataclass."""

    def test_loaded_lora_basic_fields(self) -> None:
        """Test basic field initialization."""
        lora = LoadedLora(adapter_id="org/my-lora")
        assert lora.adapter_id == "org/my-lora"
        assert lora.memory_bytes == 0
        assert lora.peft_model is None
        assert lora.loading is False

    def test_loaded_lora_with_memory(self) -> None:
        """Test with memory specified."""
        lora = LoadedLora(
            adapter_id="org/my-lora",
            memory_bytes=1024 * 1024,  # 1MB
        )
        assert lora.memory_bytes == 1024 * 1024

    def test_loaded_lora_loading_state(self) -> None:
        """Test loading state tracking."""
        lora = LoadedLora(adapter_id="org/my-lora", loading=True)
        assert lora.loading is True

        # Simulate load completion
        lora.loading = False
        assert lora.loading is False


# =============================================================================
# LoadedModel LoRA Tracking Tests
# =============================================================================


class TestLoadedModelLora:
    """Tests for LoadedModel LoRA tracking."""

    def test_loras_ordered_dict(self) -> None:
        """Test that loras is an OrderedDict for LRU tracking."""
        loaded = LoadedModel(
            config=MagicMock(),
            adapter=MagicMock(),
            device="cuda:0",
        )
        assert isinstance(loaded.loras, OrderedDict)
        assert len(loaded.loras) == 0

    def test_max_loras_default(self) -> None:
        """Test default max_loras value."""
        loaded = LoadedModel(
            config=MagicMock(),
            adapter=MagicMock(),
            device="cuda:0",
        )
        assert loaded.max_loras == DEFAULT_MAX_LORAS

    def test_total_memory_includes_loras(self) -> None:
        """Test total_memory_bytes includes both base and LoRA memory."""
        loaded = LoadedModel(
            config=MagicMock(),
            adapter=MagicMock(),
            device="cuda:0",
            memory_bytes=100 * 1024 * 1024,  # 100MB base
        )

        # Add some LoRAs
        loaded.loras["lora1"] = LoadedLora(adapter_id="lora1", memory_bytes=5 * 1024 * 1024)
        loaded.loras["lora2"] = LoadedLora(adapter_id="lora2", memory_bytes=3 * 1024 * 1024)

        # Total should be base + all LoRAs
        expected = 100 * 1024 * 1024 + 5 * 1024 * 1024 + 3 * 1024 * 1024
        assert loaded.total_memory_bytes == expected

    def test_lora_lock_lazy_creation(self) -> None:
        """Test that LoRA lock is created lazily."""
        loaded = LoadedModel(
            config=MagicMock(),
            adapter=MagicMock(),
            device="cuda:0",
        )

        # Initially None
        assert loaded._lora_lock is None

        # Created on first access
        lock = loaded.get_lora_lock()
        assert lock is not None
        assert loaded._lora_lock is lock

        # Same lock returned on subsequent calls
        assert loaded.get_lora_lock() is lock

    def test_lora_lru_order_maintained(self) -> None:
        """Test that LoRA insertion order is maintained."""
        loaded = LoadedModel(
            config=MagicMock(),
            adapter=MagicMock(),
            device="cuda:0",
        )

        loaded.loras["first"] = LoadedLora(adapter_id="first")
        loaded.loras["second"] = LoadedLora(adapter_id="second")
        loaded.loras["third"] = LoadedLora(adapter_id="third")

        # Order should be maintained
        lora_names = list(loaded.loras.keys())
        assert lora_names == ["first", "second", "third"]

    def test_lora_lru_move_to_end_on_access(self) -> None:
        """Test that accessing a LoRA moves it to the end (most recent)."""
        loaded = LoadedModel(
            config=MagicMock(),
            adapter=MagicMock(),
            device="cuda:0",
        )

        loaded.loras["first"] = LoadedLora(adapter_id="first")
        loaded.loras["second"] = LoadedLora(adapter_id="second")
        loaded.loras["third"] = LoadedLora(adapter_id="third")

        # Access "first" - should move to end
        loaded.loras.move_to_end("first")

        lora_names = list(loaded.loras.keys())
        assert lora_names == ["second", "third", "first"]


# =============================================================================
# PEFTLoRAMixin Tests
# =============================================================================


class MockAdapterWithLoRA(PEFTLoRAMixin, ModelAdapter):
    """Mock adapter for testing PEFTLoRAMixin."""

    def __init__(self) -> None:
        self._model = None
        self._device = "cuda:0"

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(inputs=["text"], outputs=["dense"])

    @property
    def dims(self) -> ModelDims:
        return ModelDims(dense=768)

    def load(self, device: str) -> None:
        self._device = device
        # Simulate loading a PyTorch model
        self._model = MagicMock()
        self._model.named_parameters = MagicMock(return_value=[])
        self._model.parameters = MagicMock(return_value=[])
        self._model.buffers = MagicMock(return_value=[])

    def unload(self) -> None:
        self._model = None

    def fetch_lora(self, lora_path: str, revision: str | None = None) -> str:
        _ = revision
        return lora_path


def _bias_free_peft() -> MagicMock:
    peft = MagicMock()
    peft.PeftConfig.from_pretrained.return_value = SimpleNamespace(peft_type="LORA", bias="none", target_modules=None)
    return peft


class TestPEFTLoRAMixin:
    """Tests for PEFTLoRAMixin."""

    def test_supports_lora_returns_true(self) -> None:
        """Test that PEFTLoRAMixin.supports_lora() returns True."""
        adapter = MockAdapterWithLoRA()
        assert adapter.supports_lora() is True

    def test_supports_hot_lora_reload_returns_true(self) -> None:
        """Test that PEFTLoRAMixin.supports_hot_lora_reload() returns True."""
        adapter = MockAdapterWithLoRA()
        assert adapter.supports_hot_lora_reload() is True

    def test_load_lora_requires_loaded_model(self) -> None:
        """Test that load_lora raises if model not loaded."""
        adapter = MockAdapterWithLoRA()
        # Don't call load() - model is None

        with pytest.raises(RuntimeError, match="Model not loaded"):
            adapter.load_lora("org/my-lora")

    def test_load_lora_first_time(self) -> None:
        """Test first LoRA load creates PeftModel."""
        with patch.dict("sys.modules", {"peft": _bias_free_peft()}):
            adapter = MockAdapterWithLoRA()
            adapter.load("cuda:0")

            # Mock PeftModel class
            mock_peft_model = MagicMock()
            mock_peft_model.named_parameters.return_value = []

            with patch("peft.PeftModel") as mock_peft_model_cls:
                mock_peft_model_cls.from_pretrained.return_value = mock_peft_model

                base_model = adapter._model
                result = adapter.load_lora("org/my-lora")
                peft_adapter_name = adapter._lora_adapter_names["org/my-lora"]

                # PeftModel.from_pretrained should be called
                mock_peft_model_cls.from_pretrained.assert_called_once_with(
                    base_model,
                    "org/my-lora",
                    adapter_name=peft_adapter_name,
                    local_files_only=True,
                )
                assert peft_adapter_name.startswith("sie_lora_")
                assert "/" not in peft_adapter_name
                assert "." not in peft_adapter_name
                assert adapter._peft_model is mock_peft_model
                assert "org/my-lora" in adapter._loaded_loras
                assert isinstance(result, int)

    def test_load_lora_additional(self) -> None:
        """Test additional LoRA uses load_adapter."""
        with patch.dict("sys.modules", {"peft": _bias_free_peft()}):
            adapter = MockAdapterWithLoRA()
            adapter.load("cuda:0")

            # Mock PeftModel class
            mock_peft_model = MagicMock()
            mock_peft_model.named_parameters.return_value = []

            with patch("peft.PeftModel") as mock_peft_model_cls:
                mock_peft_model_cls.from_pretrained.return_value = mock_peft_model

                # Load first LoRA
                adapter.load_lora("org/lora1")

                # Load second LoRA - should use load_adapter
                adapter.load_lora("org/lora2")

                second_adapter_name = adapter._lora_adapter_names["org/lora2"]
                mock_peft_model.load_adapter.assert_called_once_with(
                    "org/lora2", adapter_name=second_adapter_name, local_files_only=True
                )
                assert "org/lora1" in adapter._loaded_loras
                assert "org/lora2" in adapter._loaded_loras
                assert adapter._lora_adapter_names["org/lora1"] != second_adapter_name

    def test_load_lora_aliases_dotted_hf_repo_id_for_peft(self) -> None:
        """Test LoRA ids with dots/slashes are not passed to PEFT as adapter names."""
        with patch.dict("sys.modules", {"peft": _bias_free_peft()}):
            adapter = MockAdapterWithLoRA()
            adapter.load("cuda:0")

            mock_peft_model = MagicMock()
            mock_peft_model.named_parameters.return_value = []

            with patch("peft.PeftModel") as mock_peft_model_cls:
                mock_peft_model_cls.from_pretrained.return_value = mock_peft_model

                lora_id = "gauravprasadgp/qwen3-embedding_0.6B_lora"
                adapter.load_lora(lora_id)

                peft_adapter_name = adapter._lora_adapter_names[lora_id]
                assert peft_adapter_name != lora_id
                assert "gauravprasadgp_qwen3_embedding_0_6B_lora" in peft_adapter_name
                assert "__" in peft_adapter_name
                assert "/" not in peft_adapter_name
                assert "." not in peft_adapter_name
                mock_peft_model_cls.from_pretrained.assert_called_once()
                assert mock_peft_model_cls.from_pretrained.call_args.kwargs["adapter_name"] == peft_adapter_name
                assert lora_id in adapter._loaded_loras

    def test_peft_adapter_name_uses_hash_suffix_to_avoid_sanitized_collisions(self) -> None:
        """Test readable aliases remain distinct when sanitized names collide."""
        dotted = PEFTLoRAMixin._peft_adapter_name("org/a.b-lora")
        underscored = PEFTLoRAMixin._peft_adapter_name("org/a_b-lora")

        assert dotted != underscored
        assert dotted.startswith("sie_lora_org_a_b_lora__")
        assert underscored.startswith("sie_lora_org_a_b_lora__")

    def test_load_lora_duplicate_skipped(self) -> None:
        """Test loading same LoRA twice is skipped."""
        adapter = MockAdapterWithLoRA()
        adapter.load("cuda:0")
        adapter._loaded_loras = {"org/my-lora"}

        # Should return 0 and not raise
        result = adapter.load_lora("org/my-lora")
        assert result == 0

    def test_selecting_a_lora_when_none_is_loaded_raises(self) -> None:
        adapter = MockAdapterWithLoRA()
        adapter._peft_model = None

        with pytest.raises(ValueError, match="LoRA 'org/my-lora' is not loaded"):
            adapter.set_active_lora("org/my-lora")

        adapter.set_active_lora(None)
        assert adapter._active_lora is None

    def test_set_active_lora_to_none_disables_adapters(self) -> None:
        """Test set_active_lora(None) disables adapter layers."""
        adapter = MockAdapterWithLoRA()
        adapter._peft_model = MagicMock()
        adapter._loaded_loras = {"org/some-lora"}
        # Start with an active LoRA so switching to None will disable
        adapter._active_lora = "org/some-lora"

        adapter.set_active_lora(None)

        # Uses PEFT's disable_adapter_layers() instead of transformers' disable_adapters()
        adapter._peft_model.disable_adapter_layers.assert_called_once()
        assert adapter._active_lora is None

    def test_set_active_lora_enables_and_sets(self) -> None:
        """Test set_active_lora enables adapter layers and sets the adapter."""
        adapter = MockAdapterWithLoRA()
        adapter._peft_model = MagicMock()
        adapter._loaded_loras = {"org/my-lora"}
        adapter._lora_adapter_names = {"org/my-lora": "sie_lora_test"}

        adapter.set_active_lora("org/my-lora")

        # Uses PEFT's enable_adapter_layers() instead of transformers' enable_adapters()
        adapter._peft_model.enable_adapter_layers.assert_called_once()
        adapter._peft_model.set_adapter.assert_called_once_with("sie_lora_test")
        assert adapter._active_lora == "org/my-lora"

    def test_set_active_lora_not_loaded_raises(self) -> None:
        """Test set_active_lora raises for unloaded LoRA, naming no loaded one."""
        adapter = MockAdapterWithLoRA()
        adapter._peft_model = MagicMock()
        adapter._loaded_loras = {"/srv/loras/private-lora"}

        with pytest.raises(ValueError, match="not loaded") as raised:
            adapter.set_active_lora("org/unknown")

        assert "private-lora" not in str(raised.value)

    def test_unload_lora_not_loaded_raises(self) -> None:
        """Test unload_lora raises for unloaded LoRA."""
        adapter = MockAdapterWithLoRA()
        adapter._loaded_loras = set()

        with pytest.raises(ValueError, match="not loaded"):
            adapter.unload_lora("org/unknown")

    def test_unload_lora_deletes_adapter(self) -> None:
        """Test unload_lora deletes the adapter."""
        adapter = MockAdapterWithLoRA()
        mock_peft_model = MagicMock()
        adapter._peft_model = mock_peft_model
        adapter._loaded_loras = {"org/my-lora", "org/another-lora"}  # Keep one so model isn't unwrapped
        adapter._lora_adapter_names = {
            "org/my-lora": "sie_lora_test",
            "org/another-lora": "sie_lora_other",
        }
        adapter._active_lora = None

        adapter.unload_lora("org/my-lora")

        mock_peft_model.delete_adapter.assert_called_once_with("sie_lora_test")
        assert "org/my-lora" not in adapter._loaded_loras
        assert "org/my-lora" not in adapter._lora_adapter_names
        assert "org/another-lora" in adapter._loaded_loras  # Still present


# =============================================================================
# ErrorCode Tests
# =============================================================================


class TestLoraLoadingErrorCode:
    """Tests for LORA_LOADING error code."""

    def test_lora_loading_error_code_exists(self) -> None:
        """Test LORA_LOADING error code is defined."""
        assert hasattr(ErrorCode, "LORA_LOADING")
        assert ErrorCode.LORA_LOADING.value == "LORA_LOADING"


# =============================================================================
# Model Loader Profile LoRA Collection Tests
# =============================================================================


class TestModelLoaderProfileLoras:
    """Tests for ModelLoader._collect_profile_loras."""

    def test_collect_profile_loras_empty_profiles(self) -> None:
        """Test with no profiles."""
        from sie_server.core.model_loader import ModelLoader

        loader = ModelLoader(
            preprocessor_registry=MagicMock(),
            postprocessor_registry=MagicMock(),
            all_configs={},
        )

        config = MagicMock()
        config.profiles = {}
        config.lora_revisions.return_value = {}

        result = loader._collect_profile_loras(config)
        assert result == {}

    def test_collect_profile_loras_with_loras(self) -> None:
        """Test collecting LoRAs from profiles."""
        from sie_server.core.model_loader import ModelLoader

        loader = ModelLoader(
            preprocessor_registry=MagicMock(),
            postprocessor_registry=MagicMock(),
            all_configs={},
        )

        # Create mock profile configs with adapter_options.runtime containing lora_id
        profile1 = MagicMock()
        profile1.adapter_options.runtime = {"lora_id": "org/lora1"}

        profile2 = MagicMock()
        profile2.adapter_options.runtime = {"lora_id": "org/lora2"}

        profile3 = MagicMock()
        profile3.adapter_options.runtime = {}  # No LoRA

        config = MagicMock()
        config.profiles = {
            "legal": profile1,
            "medical": profile2,
            "default": profile3,
        }
        config.lora_revisions.return_value = {}

        result = loader._collect_profile_loras(config)
        assert result == {"org/lora1": None, "org/lora2": None}

    def test_collect_profile_loras_deduplicates(self) -> None:
        """Test that duplicate LoRAs are deduplicated."""
        from sie_server.core.model_loader import ModelLoader

        loader = ModelLoader(
            preprocessor_registry=MagicMock(),
            postprocessor_registry=MagicMock(),
            all_configs={},
        )

        # Create mock profile configs with same LoRA
        profile1 = MagicMock()
        profile1.adapter_options.runtime = {"lora_id": "org/shared-lora"}

        profile2 = MagicMock()
        profile2.adapter_options.runtime = {"lora_id": "org/shared-lora"}  # Same LoRA

        config = MagicMock()
        config.profiles = {
            "legal": profile1,
            "medical": profile2,
        }
        config.lora_revisions.return_value = {}

        result = loader._collect_profile_loras(config)
        assert result == {"org/shared-lora": None}

    @staticmethod
    def _make_loader() -> Any:
        from sie_server.core.model_loader import ModelLoader

        return ModelLoader(
            preprocessor_registry=MagicMock(),
            postprocessor_registry=MagicMock(),
            all_configs={},
        )

    @staticmethod
    def _profile(runtime: dict | None = None, loadtime: dict | None = None) -> MagicMock:
        profile = MagicMock()
        profile.adapter_options.runtime = runtime or {}
        profile.adapter_options.loadtime = loadtime or {}
        return profile

    @staticmethod
    def _config(profiles: dict, revisions: dict | None = None) -> MagicMock:
        config = MagicMock()
        config.profiles = profiles
        config.lora_revisions.return_value = revisions or {}
        return config

    def test_collect_canonical_loadtime_lora_paths_list(self) -> None:
        """Canonical key: adapter_options.loadtime["lora_paths"] as a list of paths."""
        loader = self._make_loader()
        config = self._config({"byo": self._profile(loadtime={"lora_paths": ["org/lora-a", "org/lora-b"]})})

        assert loader._collect_profile_loras(config) == {"org/lora-a": None, "org/lora-b": None}

    def test_collect_canonical_loadtime_lora_paths_dict(self) -> None:
        """The sglang dict shape (served-name -> path) contributes its paths."""
        loader = self._make_loader()
        config = self._config({"byo": self._profile(loadtime={"lora_paths": {"banking": "org/lora-a"}})})

        assert loader._collect_profile_loras(config) == {"org/lora-a": None}

    def test_collect_pinned_dict_entry_surfaces_revision(self) -> None:
        """A pinned {id, revision} dict-form value yields (id -> revision) (#2113)."""
        loader = self._make_loader()
        sha = "a" * 40
        config = self._config(
            {"byo": self._profile(loadtime={"lora_paths": {"banking": {"id": "org/lora-a", "revision": sha}}})},
            revisions={"org/lora-a": sha},
        )

        assert loader._collect_profile_loras(config) == {"org/lora-a": sha}

    def test_collect_canonical_and_legacy_alias_union(self) -> None:
        """Canonical loadtime.lora_paths and the deprecated runtime.lora_id merge."""
        loader = self._make_loader()
        config = self._config(
            {
                "new-style": self._profile(loadtime={"lora_paths": ["org/lora-new"]}),
                "legacy": self._profile(runtime={"lora_id": "org/lora-legacy"}),
            }
        )

        assert loader._collect_profile_loras(config) == {"org/lora-new": None, "org/lora-legacy": None}

    def test_include_loadtime_paths_false_skips_canonical_only(self) -> None:
        """Engine-owned adapters (sglang) must not double-load loadtime.lora_paths.

        The loader passes include_loadtime_paths=adapter.supports_hot_lora_reload();
        sglang consumes its loadtime declarations at engine launch itself, so
        only the legacy runtime.lora_id survives collection for it.
        """
        loader = self._make_loader()
        config = self._config(
            {
                "engine-owned": self._profile(
                    runtime={"lora_id": "org/lora-legacy"},
                    loadtime={"lora_paths": ["org/lora-engine"]},
                ),
            }
        )

        result = loader._collect_profile_loras(config, include_loadtime_paths=False)
        assert result == {"org/lora-legacy": None}

    def test_collect_ignores_empty_lora_paths_entries(self) -> None:
        """Empty entries and non-list/dict shapes are skipped, not crashed on."""
        loader = self._make_loader()
        config = self._config(
            {
                "empties": self._profile(loadtime={"lora_paths": ["", None]}),
                "scalar-shape": self._profile(loadtime={"lora_paths": "org/not-a-list"}),
            }
        )

        assert loader._collect_profile_loras(config) == {}


# =============================================================================
# SDK LoraLoadingError Tests
# =============================================================================


class TestSDKLoraLoadingError:
    """Tests for SDK LoraLoadingError."""

    def test_lora_loading_error_importable(self) -> None:
        """Test LoraLoadingError can be imported."""
        from sie_sdk import LoraLoadingError

        error = LoraLoadingError("Test error", lora="org/my-lora", model="bge-m3")
        assert str(error) == "Test error"
        assert error.lora == "org/my-lora"
        assert error.model == "bge-m3"


# =============================================================================
# Honest LoRA capability for forwards that cannot honor a LoRA (audit fix)
# =============================================================================


class TestBrokenFlashAdaptersHonestLoraCapability:
    """bert_flash and nomic_flash must NOT advertise LoRA support.

    LoRA capability audit: ``bert_flash`` fuses Q/K/V weights at load and runs
    attention via ``functional.linear`` on the cached tensors; ``nomic_flash``
    hand-loads raw safetensors into tensor dicts with no wrappable
    ``self._model``. In both cases a PEFT LoRA would be silently dropped
    (served without the customer's adapter, no error) — the worst failure
    class. Honest capability = base-default ``supports_lora() == False`` so
    the request path rejects with the typed 400 instead.

    Constructors only — no model weights are loaded (no heavy local compute).
    """

    @pytest.mark.parametrize("adapter_cls", [BertFlashAdapter, NomicFlashAdapter])
    def test_supports_lora_is_false(self, adapter_cls: type) -> None:
        adapter = adapter_cls(model_name_or_path="stub/model")
        assert adapter.supports_lora() is False
        assert adapter.supports_hot_lora_reload() is False

    @pytest.mark.parametrize("adapter_cls", [BertFlashAdapter, NomicFlashAdapter])
    def test_not_a_peft_mixin(self, adapter_cls: type) -> None:
        """The PEFT mixin must not be re-added without fixing the forward."""
        assert not issubclass(adapter_cls, PEFTLoRAMixin)

    @pytest.mark.parametrize("adapter_cls", [BertFlashAdapter, NomicFlashAdapter])
    def test_load_lora_raises_not_implemented(self, adapter_cls: type) -> None:
        adapter = adapter_cls(model_name_or_path="stub/model")
        with pytest.raises(NotImplementedError, match="does not support LoRA"):
            adapter.load_lora("org/customer-lora")
        with pytest.raises(NotImplementedError, match="does not support LoRA"):
            adapter.unload_lora("org/customer-lora")

    @pytest.mark.parametrize("adapter_cls", [BertFlashAdapter, NomicFlashAdapter])
    def test_set_active_lora_is_noop(self, adapter_cls: type) -> None:
        """Base-class no-op — the worker may call this with lora=None freely."""
        adapter = adapter_cls(model_name_or_path="stub/model")
        assert adapter.set_active_lora(None) is None


class TestLoraRejectionOnNonSupportingAdapters:
    """The registry must raise the typed ValueError for these adapters.

    This is the real rejection seam: ``api/encode.py`` translates this exact
    ``ValueError`` into HTTP 400 INVALID_INPUT (locked by
    ``tests/api/test_encode_endpoint.py::TestEncodeLoraRouting::``
    ``test_lora_on_non_supporting_model_returns_typed_400``). Together they
    prove a lora_id aimed at bert_flash/nomic_flash is rejected loudly instead
    of silently served from base weights.
    """

    @pytest.mark.parametrize("adapter_cls", [BertFlashAdapter, NomicFlashAdapter])
    async def test_ensure_lora_loaded_async_raises_value_error(self, adapter_cls: type) -> None:
        registry = ModelRegistry()
        adapter = adapter_cls(model_name_or_path="stub/model")
        loaded = MagicMock()
        loaded.adapter = adapter
        registry._configs["stub-model"] = MagicMock()
        registry._loaded["stub-model"] = loaded

        with pytest.raises(ValueError, match="cannot load a LoRA adapter at runtime"):
            await registry.ensure_lora_loaded_async("stub-model", "org/customer-lora")


# =============================================================================
# Staging-side target_modules validation (audit §3 negative control)
# =============================================================================


class TestValidateLoraTargetModules:
    """Direct tests for validate_lora_target_modules."""

    CALLED = frozenset({"query", "key", "value", "dense"})

    def test_no_intersection_rejects(self) -> None:
        """The audit's negative control: LoRA on modules the forward never calls."""
        with pytest.raises(ValueError, match="silently ignored"):
            validate_lora_target_modules("org/lora", ["pooler.dense2", "classifier"], self.CALLED)

    def test_intersection_passes(self) -> None:
        validate_lora_target_modules("org/lora", ["query", "value"], self.CALLED)

    def test_partial_intersection_passes(self) -> None:
        """One honored target is enough to have an effect (not zero-effect)."""
        validate_lora_target_modules("org/lora", ["classifier", "query"], self.CALLED)

    def test_dotted_target_matches_by_leaf_name(self) -> None:
        validate_lora_target_modules(
            "org/lora",
            ["encoder.layer.0.attention.self.query"],
            self.CALLED,
        )

    def test_set_shape_accepted(self) -> None:
        validate_lora_target_modules("org/lora", {"value"}, self.CALLED)

    def test_regex_string_matching_a_called_module_passes(self) -> None:
        validate_lora_target_modules("org/lora", ".*query", self.CALLED)

    def test_regex_string_matching_nothing_warns_but_does_not_raise(self, caplog: pytest.LogCaptureFixture) -> None:
        """Regexes may target full dotted paths we cannot resolve — warn only."""
        with caplog.at_level("WARNING"):
            validate_lora_target_modules("org/lora", r"pooler\.dense2", self.CALLED)
        assert "matches none" in caplog.text

    def test_empty_target_modules_skips_check(self) -> None:
        validate_lora_target_modules("org/lora", None, self.CALLED)
        validate_lora_target_modules("org/lora", [], self.CALLED)

    def test_empty_called_set_skips_check(self) -> None:
        validate_lora_target_modules("org/lora", ["anything"], frozenset())

    def test_dotted_called_names_compare_by_leaf_name(self) -> None:
        called = frozenset({"attention.self.query", "output.dense"})
        validate_lora_target_modules("org/lora", ["query", "dense"], called)
        with pytest.raises(ValueError, match="silently ignored"):
            validate_lora_target_modules("org/lora", ["classifier"], called)


class MockAdapterWithCalledModules(MockAdapterWithLoRA):
    """PEFT mixin adapter declaring the modules its forward actually calls."""

    lora_called_module_names = frozenset({"query", "value"})


class TestMixinTargetModulesValidation:
    """load_lora must consult the LoRA's PEFT config against the called set."""

    @staticmethod
    def _peft_module(target_modules: object) -> MagicMock:
        peft = MagicMock()
        peft.PeftConfig.from_pretrained.return_value = SimpleNamespace(
            peft_type="LORA", bias="none", target_modules=target_modules
        )
        mock_peft_model = MagicMock()
        mock_peft_model.named_parameters.return_value = []
        peft.PeftModel.from_pretrained.return_value = mock_peft_model
        return peft

    def test_mismatched_lora_rejected_before_wrapping(self) -> None:
        peft = self._peft_module(["pooler.dense2"])
        with patch.dict("sys.modules", {"peft": peft}):
            adapter = MockAdapterWithCalledModules()
            adapter.load("cuda:0")

            with pytest.raises(ValueError, match="silently ignored"):
                adapter.load_lora("org/mismatched-lora")

            # Rejected before any PEFT wrapping or tracking.
            peft.PeftModel.from_pretrained.assert_not_called()
            assert "org/mismatched-lora" not in adapter._loaded_loras
            assert adapter._peft_model is None

    def test_matching_lora_loads(self) -> None:
        peft = self._peft_module(["query"])
        with patch.dict("sys.modules", {"peft": peft}):
            adapter = MockAdapterWithCalledModules()
            adapter.load("cuda:0")

            adapter.load_lora("org/matching-lora")

            peft.PeftConfig.from_pretrained.assert_called_once_with("org/matching-lora", local_files_only=True)
            peft.PeftModel.from_pretrained.assert_called_once()
            assert "org/matching-lora" in adapter._loaded_loras

    def test_config_fetch_failure_fails_the_load_before_wrapping(self) -> None:
        """Without the config the bias cannot be checked, so the load fails."""
        peft = self._peft_module(["query"])
        peft.PeftConfig.from_pretrained.side_effect = RuntimeError("offline")
        with patch.dict("sys.modules", {"peft": peft}):
            adapter = MockAdapterWithCalledModules()
            adapter.load("cuda:0")

            with pytest.raises(RuntimeError, match="offline"):
                adapter.load_lora("org/unfetchable-lora")

            peft.PeftModel.from_pretrained.assert_not_called()
            assert "org/unfetchable-lora" not in adapter._loaded_loras
            assert adapter._peft_model is None

    def test_default_none_declaration_skips_check(self) -> None:
        """Standard-forward adapters (no declaration) skip the target_modules check."""
        peft = self._peft_module(["anything"])
        with patch.dict("sys.modules", {"peft": peft}):
            adapter = MockAdapterWithLoRA()
            adapter.load("cuda:0")

            adapter.load_lora("org/any-lora")

            peft.PeftConfig.from_pretrained.assert_called_once_with("org/any-lora", local_files_only=True)
            peft.PeftModel.from_pretrained.assert_called_once()
            assert "org/any-lora" in adapter._loaded_loras


# =============================================================================
# LoRAs that train biases (per-request isolation)
# =============================================================================


class TestMixinBiasRefusal:
    """load_lora refuses a LoRA that trains biases before PEFT sees the model."""

    @staticmethod
    def _peft_module(biases: dict[str, str]) -> MagicMock:
        peft = MagicMock()
        peft.PeftConfig.from_pretrained.side_effect = lambda path, revision=None, *, local_files_only=False: (
            SimpleNamespace(peft_type="LORA", bias=biases[path], target_modules=None)
        )
        mock_peft_model = MagicMock()
        mock_peft_model.named_parameters.return_value = []
        peft.PeftModel.from_pretrained.return_value = mock_peft_model
        return peft

    @pytest.mark.parametrize("bias", ["all", "lora_only"])
    def test_first_lora_refused_before_wrapping(self, bias: str) -> None:
        revision = "b" * 40
        peft = self._peft_module({"org/bias-lora": bias})
        with patch.dict("sys.modules", {"peft": peft}):
            adapter = MockAdapterWithLoRA()
            adapter.load("cuda:0")
            base_model = adapter._model

            with pytest.raises(ValueError, match=f"bias={bias!r}"):
                adapter.load_lora("org/bias-lora", revision=revision)

            peft.PeftConfig.from_pretrained.assert_called_once_with("org/bias-lora", local_files_only=True)
            peft.PeftModel.from_pretrained.assert_not_called()
            assert adapter._peft_model is None
            assert adapter._model is base_model
            assert "org/bias-lora" not in adapter._loaded_loras

    def test_additional_lora_refused_before_load_adapter(self) -> None:
        peft = self._peft_module({"org/plain-lora": "none", "org/bias-lora": "all"})
        with patch.dict("sys.modules", {"peft": peft}):
            adapter = MockAdapterWithLoRA()
            adapter.load("cuda:0")
            adapter.load_lora("org/plain-lora")

            with pytest.raises(ValueError, match="bias='all'"):
                adapter.load_lora("org/bias-lora")

            peft.PeftModel.from_pretrained.return_value.load_adapter.assert_not_called()
            assert adapter._loaded_loras == {"org/plain-lora"}


class _TinyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(4, 4)
        self.out = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.query(x)))


def _tiny_encoder() -> _TinyEncoder:
    model = _TinyEncoder()
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator))
    return model


def _probe() -> torch.Tensor:
    return torch.randn(3, 4, generator=torch.Generator().manual_seed(1))


def _save_tiny_lora(path: Path, *, bias: str) -> str:
    trained = get_peft_model(
        _tiny_encoder(),
        LoraConfig(r=2, target_modules=["query"], bias=bias, init_lora_weights=False),
    )
    with torch.no_grad():
        for name, parameter in trained.named_parameters():
            if parameter.requires_grad and name.endswith(".bias"):
                parameter.add_(1.0)
    trained.save_pretrained(str(path))
    return str(path)


def _snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def _unchanged(model: nn.Module, snapshot: dict[str, torch.Tensor]) -> bool:
    state = model.state_dict()
    return state.keys() == snapshot.keys() and all(torch.equal(state[name], snapshot[name]) for name in snapshot)


def _tiny_config(lora_paths: list[str] | None = None) -> ModelConfig:
    loadtime = {"lora_paths": lora_paths} if lora_paths else {}
    return ModelConfig(
        sie_id="t/tiny",
        hf_id="org/tiny",
        tasks=Tasks(encode=EncodeTask(dense=EmbeddingDim(dim=2))),
        profiles={
            "default": ProfileConfig(
                adapter_path="mod:Cls",
                max_batch_tokens=8,
                adapter_options=AdapterOptions(loadtime=loadtime),
            )
        },
    )


class TinyLoRAAdapter(MockAdapterWithLoRA):
    """PEFT mixin adapter over a real two-layer torch model, fetching LoRAs for real."""

    fetch_lora = PEFTLoRAMixin.fetch_lora

    def load(self, device: str) -> None:
        self._device = device
        self._model = _tiny_encoder()


class TestBiasLoraIsolation:
    """Real PEFT: a LoRA that trains biases never reaches the shared base model."""

    @pytest.mark.filterwarnings("ignore:Careful, disabling adapter layers:UserWarning")
    def test_peft_keeps_trained_biases_when_the_adapter_is_disabled(self, tmp_path: Path) -> None:
        """The reason for the refusal: disabling such a LoRA does not restore the base outputs."""
        lora = _save_tiny_lora(tmp_path, bias="all")
        model = _tiny_encoder()
        expected = model(_probe())

        peft_model = PeftModel.from_pretrained(model, lora)
        peft_model.disable_adapter_layers()

        assert not torch.equal(peft_model(_probe()), expected)

    @pytest.mark.parametrize("bias", ["all", "lora_only"])
    def test_bias_lora_refused_with_the_base_model_unchanged(self, tmp_path: Path, bias: str) -> None:
        lora = _save_tiny_lora(tmp_path, bias=bias)
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        base_model = adapter._model
        snapshot = _snapshot(base_model)

        with pytest.raises(ValueError, match=f"bias={bias!r}"):
            adapter.load_lora(lora)

        assert adapter._model is base_model
        assert adapter._peft_model is None
        assert lora not in adapter._loaded_loras
        assert _unchanged(base_model, snapshot)

    def test_bias_free_lora_leaves_base_outputs_unchanged(self, tmp_path: Path) -> None:
        lora = _save_tiny_lora(tmp_path, bias="none")
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        expected = adapter._model(_probe())

        adapter.load_lora(lora)
        assert torch.equal(adapter._model(_probe()), expected)

        adapter.set_active_lora(lora)
        assert not torch.equal(adapter._model(_probe()), expected)

        adapter.set_active_lora(None)
        assert torch.equal(adapter._model(_probe()), expected)

    def test_declared_bias_lora_is_skipped_and_the_model_loads(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        lora = _save_tiny_lora(tmp_path, bias="all")
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        snapshot = _snapshot(adapter._model)
        loader = ModelLoader(
            preprocessor_registry=MagicMock(),
            postprocessor_registry=MagicMock(),
            all_configs={},
        )

        loaded = loader._finish_load("t/tiny", "cpu", adapter, _tiny_config([lora]))

        assert lora not in loaded.loras
        assert adapter._peft_model is None
        assert _unchanged(adapter._model, snapshot)
        assert "bias='all'" in caplog.text

    async def test_request_time_bias_lora_is_refused(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        lora = _save_tiny_lora(tmp_path, bias="all")
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        snapshot = _snapshot(adapter._model)
        config = _tiny_config([lora])
        loaded = LoadedModel(config=config, adapter=adapter, device="cpu")
        registry = ModelRegistry()
        registry._configs["t/tiny"] = config
        registry._loaded["t/tiny"] = loaded

        assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (False, True)
        await asyncio.gather(*registry._background_tasks)

        assert lora not in loaded.loras
        assert adapter._peft_model is None
        assert _unchanged(adapter._model, snapshot)
        assert "bias='all'" in caplog.text


# =============================================================================
# Pinned-revision serving tests (#2113)
# =============================================================================


class TestPinnedLoraServing:
    """Pins are honored on the hot-reload preload path and rejected elsewhere."""

    SHA = "a" * 40

    def _pinned_config(self) -> Any:
        from sie_server.config.model import (
            AdapterOptions,
            EmbeddingDim,
            EncodeTask,
            ModelConfig,
            ProfileConfig,
            Tasks,
        )

        return ModelConfig(
            sie_id="t/pinned",
            hf_id="org/base",
            tasks=Tasks(encode=EncodeTask(dense=EmbeddingDim(dim=8))),
            profiles={
                "default": ProfileConfig(
                    adapter_path="mod:Cls",
                    max_batch_tokens=8,
                    adapter_options=AdapterOptions(
                        loadtime={"lora_paths": {"bank": {"id": "acme/l", "revision": self.SHA}}}
                    ),
                )
            },
        )

    @staticmethod
    def _finish_load_adapter(lora_cap: Any) -> MagicMock:
        adapter = MagicMock()
        adapter.get_postprocessors.return_value = None
        adapter.get_preprocessor.return_value = None
        adapter.memory_footprint.return_value = 0
        adapter.lora_capability.return_value = lora_cap
        adapter.lora_runtime_config.return_value = None
        return adapter

    @staticmethod
    def _loader() -> Any:
        from sie_server.core.model_loader import ModelLoader

        return ModelLoader(
            preprocessor_registry=MagicMock(),
            postprocessor_registry=MagicMock(),
            all_configs={},
        )

    def test_hot_reload_preload_passes_the_pinned_revision(self) -> None:
        lora_cap = MagicMock()
        lora_cap.supports_hot_lora_reload.return_value = True
        lora_cap.load_lora.return_value = 0
        adapter = self._finish_load_adapter(lora_cap)

        loaded = self._loader()._finish_load("t/pinned", "cpu", adapter, self._pinned_config())

        lora_cap.load_lora.assert_called_once_with("acme/l", revision=self.SHA)
        assert "acme/l" in loaded.loras

    def test_engine_owned_adapter_rejects_a_pin_loudly(self) -> None:
        """Sglang consumes bare ids at engine launch — a pin it cannot apply must
        fail the load, not silently resolve the default branch (#2113).
        """
        lora_cap = MagicMock()
        lora_cap.supports_hot_lora_reload.return_value = False
        adapter = self._finish_load_adapter(lora_cap)

        with pytest.raises(ValueError, match="cannot honor a pin"):
            self._loader()._finish_load("t/pinned", "cpu", adapter, self._pinned_config())

    def test_lora_less_adapter_rejects_a_pin_loudly(self) -> None:
        adapter = self._finish_load_adapter(None)

        with pytest.raises(ValueError, match="cannot honor a pin"):
            self._loader()._finish_load("t/pinned", "cpu", adapter, self._pinned_config())


# =============================================================================
# Declared-only loading and base-preserving adapter configs
# =============================================================================


def _save_plain_lora(path: Path, **config_overrides: Any) -> str:
    trained = get_peft_model(
        _tiny_encoder(), LoraConfig(r=2, target_modules=["query"], bias="none", init_lora_weights=False)
    )
    trained.save_pretrained(str(path))
    if config_overrides:
        config_path = path / "adapter_config.json"
        config = json.loads(config_path.read_text())
        config.update(config_overrides)
        config_path.write_text(json.dumps(config))
    return str(path)


def _registry_serving(adapter: ModelAdapter, config: ModelConfig, **loaded_fields: Any) -> tuple[ModelRegistry, Any]:
    loaded = LoadedModel(config=config, adapter=adapter, device="cpu", **loaded_fields)
    registry = ModelRegistry()
    registry._configs[config.sie_id] = config
    registry._loaded[config.sie_id] = loaded
    return registry, loaded


class TestRegistryLoadsOnlyDeclaredLoras:
    async def test_an_undeclared_lora_is_refused_before_any_load(self, tmp_path: Path) -> None:
        lora = _save_plain_lora(tmp_path / "undeclared")
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        registry, loaded = _registry_serving(adapter, _tiny_config())

        with pytest.raises(ValueError, match="does not declare"):
            await registry.ensure_lora_loaded_async("t/tiny", lora)

        assert not registry._background_tasks
        assert lora not in loaded.loras
        assert adapter._peft_model is None

    async def test_a_declared_lora_loads(self, tmp_path: Path) -> None:
        lora = _save_plain_lora(tmp_path / "declared")
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        registry, _ = _registry_serving(adapter, _tiny_config([lora]))

        assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (False, True)
        await asyncio.gather(*registry._background_tasks)

        assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (True, False)
        assert adapter._loaded_loras == {lora}


class TestBaseMutatingLoraConfigs:
    """A LoRA config whose loading rewrites shared base weights is refused before PEFT sees it."""

    @pytest.mark.parametrize("initializer", ["pissa", "pissa_niter_4", "olora"])
    def test_real_peft_initializers_that_rewrite_the_base_are_refused(self, tmp_path: Path, initializer: str) -> None:
        plain = _save_plain_lora(tmp_path / "plain")
        mutating = _save_plain_lora(tmp_path / "mutating", init_lora_weights=initializer)
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        adapter.load_lora(plain)
        expected = adapter._model(_probe())

        with pytest.raises(ValueError, match="init_lora_weights"):
            adapter.load_lora(mutating)

        adapter.set_active_lora(None)
        assert torch.equal(adapter._model(_probe()), expected)
        assert adapter._loaded_loras == {plain}

    @pytest.mark.parametrize("initializer", [True, False, "gaussian", "eva", "orthogonal"])
    def test_initializers_that_touch_only_the_adapter_are_accepted(self, initializer: object) -> None:
        config = SimpleNamespace(peft_type="LORA", bias="none", init_lora_weights=initializer)
        TinyLoRAAdapter()._check_lora_config("org/lora", config)

    @pytest.mark.parametrize("initializer", ["corda", "loftq", "lora_ga", "olora", "pissa", "PiSSA", "unknown"])
    def test_other_initializers_are_refused(self, initializer: str) -> None:
        config = SimpleNamespace(peft_type="LORA", bias="none", init_lora_weights=initializer)
        with pytest.raises(ValueError, match="init_lora_weights"):
            TinyLoRAAdapter()._check_lora_config("org/lora", config)

    @pytest.mark.parametrize(
        ("field", "value"),
        [("layer_replication", [[0, 2], [1, 3]]), ("megatron_config", {"tensor_model_parallel_size": 1})],
    )
    def test_fields_that_change_the_base_model_are_refused(self, field: str, value: object) -> None:
        config = SimpleNamespace(peft_type="LORA", bias="none", init_lora_weights=True, **{field: value})
        with pytest.raises(ValueError, match=field):
            TinyLoRAAdapter()._check_lora_config("org/lora", config)

    @pytest.mark.parametrize("peft_type", ["IA3", "OFT", "PROMPT_TUNING", None])
    def test_an_adapter_that_is_not_a_lora_is_refused(self, peft_type: str | None) -> None:
        config = SimpleNamespace(peft_type=peft_type, bias="none", init_lora_weights=True)
        with pytest.raises(ValueError, match="not a LoRA"):
            TinyLoRAAdapter()._check_lora_config("org/lora", config)


class _GatedTinyLoRAAdapter(TinyLoRAAdapter):
    """Each LoRA load waits for its gate, so a test can order loads against eviction and batches."""

    def __init__(self, gates: dict[str, threading.Event]) -> None:
        super().__init__()
        self.gates = gates

    def load_lora(self, lora_path: str, revision: str | None = None, *, source: str | None = None) -> int:
        gate = self.gates.get(lora_path)
        if gate is not None:
            assert gate.wait(10)
        return super().load_lora(lora_path, revision=revision, source=source)


class TestRegistryLoraLifecycle:
    def test_final_peft_unload_restores_base_and_allows_reload(self, tmp_path: Path) -> None:
        lora = _save_plain_lora(tmp_path / "adapter")
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        expected = adapter._model(_probe()).detach()
        for _ in range(2):
            adapter.load_lora(lora)
            adapter.set_active_lora(lora)
            assert not torch.equal(adapter._model(_probe()).detach(), expected)
            adapter.unload_lora(lora)
            assert adapter._peft_model is None
            assert not adapter._loaded_loras
            assert not any(isinstance(module, BaseTunerLayer) for module in adapter._model.modules())
            assert torch.equal(adapter._model(_probe()).detach(), expected)

    async def test_loading_lora_reserves_capacity_until_it_can_be_evicted(self, tmp_path: Path) -> None:
        first = _save_plain_lora(tmp_path / "first")
        second = _save_plain_lora(tmp_path / "second")
        gates = {first: threading.Event(), second: threading.Event()}
        adapter = _GatedTinyLoRAAdapter(gates)
        adapter.load("cpu")
        registry, loaded = _registry_serving(adapter, _tiny_config([first, second]), max_loras=1)

        assert await registry.ensure_lora_loaded_async("t/tiny", first) == (False, True)
        first_load = next(iter(registry._background_tasks))
        assert await registry.ensure_lora_loaded_async("t/tiny", second) == (False, True)
        assert list(loaded.loras) == [first]

        gates[first].set()
        await first_load
        assert await registry.ensure_lora_loaded_async("t/tiny", second) == (False, True)
        gates[second].set()
        await asyncio.gather(*registry._background_tasks)

        assert list(loaded.loras) == [second]
        assert adapter._loaded_loras == {second}

    async def test_a_loaded_lora_is_ready_without_waiting_for_the_lora_lock(self, tmp_path: Path) -> None:
        lora = _save_plain_lora(tmp_path / "loaded")
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        adapter.load_lora(lora)
        registry, loaded = _registry_serving(adapter, _tiny_config([lora]))
        loaded.loras[lora] = LoadedLora(adapter_id=lora)

        async with loaded.get_lora_lock():
            ready = await asyncio.wait_for(registry.ensure_lora_loaded_async("t/tiny", lora), 1)

        assert ready == (True, False)

    async def test_a_lora_loads_while_the_models_worker_is_stopped(self, tmp_path: Path) -> None:
        lora = _save_plain_lora(tmp_path / "declared")
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        worker = ModelWorker(adapter, WorkerConfig(max_batch_wait_ms=1))
        await worker.start()
        await worker.stop()
        registry, _ = _registry_serving(adapter, _tiny_config([lora]), worker=worker)

        assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (False, True)
        await asyncio.gather(*registry._background_tasks)

        assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (True, False)
        assert adapter._loaded_loras == {lora}

    async def test_a_lora_load_waits_for_the_batch_in_flight(self, tmp_path: Path) -> None:
        first = _save_plain_lora(tmp_path / "first")
        second = _save_plain_lora(tmp_path / "second")
        in_forward = threading.Event()
        release_forward = threading.Event()
        adapter = _BlockingForwardAdapter(in_forward, release_forward)
        adapter.load("cpu")
        adapter.load_lora(first)
        adapter.set_active_lora(first)
        with_first = adapter._model(_probe()).detach().clone()
        adapter.set_active_lora(None)
        worker = ModelWorker(adapter, WorkerConfig(max_batch_wait_ms=1))
        registry, loaded = _registry_serving(adapter, _tiny_config([first, second]), worker=worker)
        loaded.loras[first] = LoadedLora(adapter_id=first)
        await worker.start()
        try:
            future = await worker.submit([make_text_item([1], 0)], [Item(text="x")], ["dense"], options={"lora": first})
            assert await asyncio.to_thread(in_forward.wait, 10)

            assert await registry.ensure_lora_loaded_async("t/tiny", second) == (False, True)
            load_finished_during_batch = await asyncio.to_thread(_wait_until, lambda: second in adapter._loaded_loras)
            release_forward.set()
            result = await asyncio.wait_for(future, 10)
            await asyncio.gather(*registry._background_tasks)
        finally:
            release_forward.set()
            await worker.stop()

        assert torch.allclose(torch.as_tensor(result.output.dense[0]), with_first[0])
        assert not load_finished_during_batch
        assert adapter._loaded_loras == {first, second}


def _wait_until(condition: Callable[[], bool], timeout_s: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


class _BlockingForwardAdapter(TinyLoRAAdapter):
    """A forward that signals it started and waits for release before reading the adapter state."""

    def __init__(self, in_forward: threading.Event, release_forward: threading.Event) -> None:
        super().__init__()
        self._in_forward = in_forward
        self._release_forward = release_forward

    def encode(self, items: list[Item], output_types: list[str], **kwargs: Any) -> EncodeOutput:
        _ = (output_types, kwargs)
        self._in_forward.set()
        assert self._release_forward.wait(10)
        with torch.no_grad():
            dense = self._model(_probe()[: len(items)]).numpy()
        return EncodeOutput(dense=dense, batch_size=len(items), dense_dim=2)


class _GatedFetchAdapter(_BlockingForwardAdapter):
    """Each fetch waits for its gate, or fails when the LoRA is listed as failing; fetches are counted."""

    def __init__(self, fetch_gates: dict[str, threading.Event], failing: set[str] | None = None) -> None:
        super().__init__(threading.Event(), threading.Event())
        self._release_forward.set()
        self.fetch_gates = fetch_gates
        self.failing = failing or set()
        self.fetches: list[str] = []

    def fetch_lora(self, lora_path: str, revision: str | None = None) -> str:
        self.fetches.append(lora_path)
        gate = self.fetch_gates.get(lora_path)
        if gate is not None:
            assert gate.wait(10)
        if lora_path in self.failing:
            msg = f"LoRA '{lora_path}' could not be fetched"
            raise OSError(msg)
        return PEFTLoRAMixin.fetch_lora(self, lora_path, revision)


def _embedding_with_tiny_model() -> PyTorchEmbeddingAdapter:
    """A production PEFT-mixin adapter over the two-layer torch model, without a checkpoint download."""
    adapter = PyTorchEmbeddingAdapter("org/tiny")
    adapter._model = _tiny_encoder()
    return adapter


class TestPeftLoraLoadsOnlyTheFetchedDirectory:
    """The PEFT mixin attaches only the directory its own fetch validated, and reads it from disk alone."""

    def test_a_source_that_fetch_did_not_return_is_refused(self, tmp_path: Path) -> None:
        adapter = _embedding_with_tiny_model()
        lora = _save_plain_lora(tmp_path / "a")
        other = _save_plain_lora(tmp_path / "b")

        with pytest.raises(ValueError, match="fetch_lora returned"):
            adapter.load_lora(lora, source=lora)
        adapter.fetch_lora(other)
        with pytest.raises(ValueError, match="fetch_lora returned"):
            adapter.load_lora(lora, source=other)
        assert adapter._peft_model is None

        source = adapter.fetch_lora(lora)
        with pytest.raises(ValueError, match="fetch_lora returned"):
            adapter.load_lora(lora, revision="c" * 40, source=source)
        assert adapter.load_lora(lora, source=source) > 0
        assert lora in adapter._loaded_loras

    @pytest.mark.parametrize("content", ["[]", "null", '{"peft_type": "NEW"}', "{}"])
    def test_a_config_that_declares_no_lora_is_refused_for_good(self, tmp_path: Path, content: str) -> None:
        lora = _save_plain_lora(tmp_path / "wrong")
        (Path(lora) / "adapter_config.json").write_text(content)

        with pytest.raises(ValueError, match="LoRA configuration must") as failed:
            _embedding_with_tiny_model().fetch_lora(lora)
        assert permanent_lora_failure(failed.value) == str(failed.value)

    def test_a_repo_id_source_never_reaches_the_hub(self, monkeypatch: pytest.MonkeyPatch) -> None:
        adapter = _embedding_with_tiny_model()
        connect = MagicMock(side_effect=AssertionError("network forbidden"))
        monkeypatch.setattr(socket.socket, "connect", connect)

        with pytest.raises(ValueError, match="fetch_lora returned"):
            adapter.load_lora("org/remote-lora", source="org/remote-lora")
        connect.assert_not_called()
        assert adapter._peft_model is None

    def test_peft_reads_the_fetched_directory_with_local_files_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        adapter = _embedding_with_tiny_model()
        calls: list[tuple[str, dict[str, Any]]] = []

        def spy(name: str, original: Callable[..., Any]) -> Callable[..., Any]:
            def record(*args: Any, **kwargs: Any) -> Any:
                calls.append((name, kwargs))
                return original(*args, **kwargs)

            return record

        monkeypatch.setattr(PeftConfig, "from_pretrained", spy("config", PeftConfig.from_pretrained))
        monkeypatch.setattr(PeftModel, "from_pretrained", spy("model", PeftModel.from_pretrained))
        monkeypatch.setattr(PeftModel, "load_adapter", spy("adapter", PeftModel.load_adapter))
        first = _save_plain_lora(tmp_path / "first")
        second = _save_plain_lora(tmp_path / "second")

        adapter.load_lora(first, source=adapter.fetch_lora(first))
        adapter.load_lora(second, source=adapter.fetch_lora(second))

        assert {name for name, _ in calls} == {"config", "model", "adapter"}
        assert all(kwargs.get("local_files_only") is True for _, kwargs in calls), calls


class TestLoraFetchOutsideInference:
    async def test_a_base_batch_completes_while_a_lora_fetch_is_blocked(self, tmp_path: Path) -> None:
        lora = _save_plain_lora(tmp_path / "slow")
        gate = threading.Event()
        adapter = _GatedFetchAdapter({lora: gate})
        adapter.load("cpu")
        worker = ModelWorker(adapter, WorkerConfig(max_batch_wait_ms=1))
        registry, _ = _registry_serving(adapter, _tiny_config([lora]), worker=worker)
        await worker.start()
        try:
            assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (False, True)
            assert await asyncio.to_thread(_wait_until, lambda: adapter.fetches == [lora])

            base = await worker.submit([make_text_item([1], 0)], [Item(text="x")], ["dense"])
            result = await asyncio.wait_for(base, 5)

            gate.set()
            await asyncio.gather(*registry._background_tasks)
        finally:
            gate.set()
            await worker.stop()

        assert result.output.dense is not None
        assert adapter._loaded_loras == {lora}
        assert adapter.fetches == [lora]

    async def test_a_failing_lora_is_not_fetched_again_inside_its_backoff(self, tmp_path: Path) -> None:
        lora = _save_plain_lora(tmp_path / "failing")
        adapter = _GatedFetchAdapter({}, failing={lora})
        adapter.load("cpu")
        registry, loaded = _registry_serving(adapter, _tiny_config([lora]))

        assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (False, True)
        await asyncio.gather(*registry._background_tasks)
        assert registry.lora_load_failed("t/tiny", lora)
        first_wait = registry.lora_retry_after_s("t/tiny", lora)

        for _ in range(5):
            assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (False, True)
        assert not registry._background_tasks
        assert adapter.fetches == [lora]
        assert 1 < first_wait <= 5

        loaded.lora_failures[lora].retry_at = time.monotonic() - 1
        assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (False, True)
        await asyncio.gather(*registry._background_tasks)

        assert adapter.fetches == [lora, lora]
        assert loaded.lora_failures[lora].attempts == 2
        assert registry.lora_retry_after_s("t/tiny", lora) > 5

        adapter.failing.clear()
        loaded.lora_failures[lora].retry_at = time.monotonic() - 1
        assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (False, True)
        await asyncio.gather(*registry._background_tasks)

        assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (True, False)
        assert lora not in loaded.lora_failures

    async def test_a_hub_lora_is_fetched_once_at_its_revision_and_loaded_from_that_snapshot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        snapshot = _save_plain_lora(tmp_path / "snapshot")
        calls: list[tuple[str, str | None]] = []

        def resolve_source(repo_id: str, revision: str | None = None) -> Path:
            calls.append((repo_id, revision))
            return Path(snapshot)

        monkeypatch.setattr(peft_lora_mixin, "resolve_lora_source", resolve_source)
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        expected = adapter._model(_probe()).detach().clone()
        revision = "c" * 40

        adapter.load_lora("org/hub-lora", revision=revision)
        adapter.set_active_lora("org/hub-lora")

        assert calls == [("org/hub-lora", revision)]
        assert not torch.allclose(adapter._model(_probe()), expected)


def test_peft_loads_pinned_cluster_adapter_with_network_denied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    revision = "c" * 40
    cluster = tmp_path / "cluster"
    cached = cluster / "models--org--adapter" / "snapshots" / revision
    cached.parent.mkdir(parents=True)
    _save_plain_lora(cached)
    monkeypatch.setenv("SIE_LOCAL_CACHE", str(tmp_path / "local"))
    monkeypatch.setenv("SIE_CLUSTER_CACHE", str(cluster))
    monkeypatch.setenv("SIE_HF_FALLBACK", "false")
    monkeypatch.setattr(socket.socket, "connect", MagicMock(side_effect=AssertionError("network forbidden")))
    monkeypatch.setattr("huggingface_hub.snapshot_download", MagicMock(side_effect=AssertionError("Hub forbidden")))
    adapter = TinyLoRAAdapter()
    adapter.load("cpu")
    try:
        baseline = adapter._model(_probe()).detach().clone()
        adapter.load_lora("org/adapter", revision=revision)
        adapter.set_active_lora("org/adapter")
        assert not torch.allclose(adapter._model(_probe()), baseline)
        adapter.set_active_lora(None)
        assert torch.equal(adapter._model(_probe()), baseline)
        adapter.unload_lora("org/adapter")
    finally:
        adapter.unload()


class TestLoraWeightKeys:
    @pytest.mark.parametrize(
        "key",
        [
            "base_model.model.query.lora_A.weight",
            "base_model.model.query.lora_B.weight",
            "base_model.model.query.lora_B.bias",
            "base_model.model.query.lora_magnitude_vector",
            "base_model.model.emb.lora_embedding_A",
            "base_model.model.emb.lora_embedding_B",
        ],
    )
    def test_a_lora_parameter_is_accepted(self, key: str) -> None:
        assert peft_lora_mixin.is_lora_weight_key(key)

    @pytest.mark.parametrize(
        "key",
        [
            "base_model.model.out.weight",
            "base_model.model.out.bias",
            "base_model.model.query.lora_A.bias",
            "base_model.model.query.lora_A",
            "base_model.model.lora_A.out.weight",
            "base_model.model.out.weight.lora_A",
            "base_model.model.query.lora_A.lora_B.weight",
            "base_model.model.query.modules_to_save.weight",
            "lora_A",
        ],
    )
    def test_any_other_tensor_is_refused(self, key: str) -> None:
        assert not peft_lora_mixin.is_lora_weight_key(key)


def _save_rank_mismatched_lora(path: Path) -> str:
    """A LoRA on ``query`` and ``out`` whose ``out.lora_A`` has rank 3 where its config says 2.

    Every tensor name is a LoRA parameter, so the adapter passes the fetch
    checks; PEFT injects its layers and copies the ``query`` tensors before the
    ``out`` shape mismatch fails the load.
    """
    trained = get_peft_model(
        _tiny_encoder(), LoraConfig(r=2, target_modules=["query", "out"], bias="none", init_lora_weights=False)
    )
    trained.save_pretrained(str(path))
    weights = path / "adapter_model.safetensors"
    tensors = load_file(str(weights))
    tensors["base_model.model.out.lora_A.weight"] = torch.ones(3, 4)
    save_file(tensors, str(weights))
    return str(path)


async def _load_in_background(registry: ModelRegistry, lora: str) -> None:
    assert await registry.ensure_lora_loaded_async("t/tiny", lora) == (False, True)
    await asyncio.gather(*registry._background_tasks)


async def _encode_one(worker: ModelWorker, lora: str | None) -> torch.Tensor:
    future = await worker.submit(
        [make_text_item([1], 0)], [Item(text="x")], ["dense"], options={"lora": lora} if lora else None
    )
    result = await asyncio.wait_for(future, 5)
    return torch.as_tensor(result.output.dense[0])


class TestFailedLoraAttach:
    """A LoRA whose attach fails after PEFT injected its layers leaves the shared model as it was."""

    @pytest.mark.parametrize("after_a_loaded_lora", [False, True])
    async def test_base_batches_are_unchanged_after_a_failed_attach_and_its_retry(
        self, tmp_path: Path, after_a_loaded_lora: bool
    ) -> None:
        loaded_lora = _save_plain_lora(tmp_path / "loaded")
        broken = _save_rank_mismatched_lora(tmp_path / "broken")
        adapter = _GatedFetchAdapter({})
        adapter.load("cpu")
        base = adapter._model(_probe()[:1]).detach()[0]
        worker = ModelWorker(adapter, WorkerConfig(max_batch_wait_ms=1))
        registry, loaded = _registry_serving(adapter, _tiny_config([loaded_lora, broken]), worker=worker)
        await worker.start()
        try:
            if after_a_loaded_lora:
                await _load_in_background(registry, loaded_lora)
                with_lora = await _encode_one(worker, loaded_lora)
            base_after: list[torch.Tensor] = []
            for attempt in (1, 2):
                await _load_in_background(registry, broken)
                assert loaded.lora_failures[broken].attempts == attempt
                loaded.lora_failures[broken].retry_at = time.monotonic() - 1
                base_after.append(await _encode_one(worker, None))
            if after_a_loaded_lora:
                with_lora_after = await _encode_one(worker, loaded_lora)
        finally:
            await worker.stop()

        assert all(torch.equal(output, base) for output in base_after)
        assert broken not in adapter._loaded_loras
        if after_a_loaded_lora:
            assert not torch.equal(with_lora, base)
            assert torch.equal(with_lora_after, with_lora)
            assert adapter._peft_adapter_name(broken) not in adapter._peft_model.peft_config
        else:
            assert adapter._peft_model is None
            assert not any(isinstance(module, BaseTunerLayer) for module in adapter._model.modules())
            assert not hasattr(adapter._model, "peft_config")

    @pytest.mark.parametrize("after_a_loaded_lora", [False, True])
    def test_a_declared_lora_whose_preload_fails_leaves_the_base_model_unchanged(
        self, tmp_path: Path, after_a_loaded_lora: bool
    ) -> None:
        broken = _save_rank_mismatched_lora(tmp_path / "broken")
        declared = [_save_plain_lora(tmp_path / "loaded"), broken] if after_a_loaded_lora else [broken]
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")
        expected = adapter._model(_probe()).detach()
        loader = ModelLoader(
            preprocessor_registry=MagicMock(),
            postprocessor_registry=MagicMock(),
            all_configs={},
        )

        loaded = loader._finish_load("t/tiny", "cpu", adapter, _tiny_config(declared))

        assert list(loaded.loras) == declared[:-1]
        adapter.set_active_lora(None)
        assert torch.equal(adapter._model(_probe()), expected)
        if after_a_loaded_lora:
            assert adapter._peft_adapter_name(broken) not in adapter._peft_model.peft_config
        else:
            assert adapter._peft_model is None
            assert not any(isinstance(module, BaseTunerLayer) for module in adapter._model.modules())

    @pytest.mark.parametrize("field", ["modules_to_save", "trainable_token_indices"])
    def test_a_lora_that_replaces_whole_base_modules_is_refused(self, field: str) -> None:
        config = SimpleNamespace(peft_type="LORA", bias="none", init_lora_weights=True, **{field: ["out"]})
        with pytest.raises(ValueError, match=field):
            TinyLoRAAdapter()._check_lora_config("org/lora", config)


def _engine_owned_lora_config() -> ModelConfig:
    return ModelConfig(
        sie_id="t/engine",
        hf_id="org/engine",
        tasks=Tasks(encode=EncodeTask(dense=EmbeddingDim(dim=2))),
        profiles={
            "default": ProfileConfig(
                adapter_path="mod:Cls",
                max_batch_tokens=8,
                adapter_options=AdapterOptions(loadtime={"lora_paths": {"legal": "org/legal-lora"}}),
            )
        },
    )


class _StartupOnlyEmbeddingAdapter(SGLangEmbeddingAdapter):
    """A non-reloadable engine for the generic capability-absence contract."""

    def lora_capability(self):
        return None


class TestEngineOwnedLoras:
    """An adapter whose engine loads its LoRAs at launch answers a load request with a terminal error."""

    async def test_a_declared_source_is_refused_without_a_load_or_a_backoff(self) -> None:
        adapter = _StartupOnlyEmbeddingAdapter("org/engine", lora_paths={"legal": "org/legal-lora"})
        registry, loaded = _registry_serving(adapter, _engine_owned_lora_config())
        checker = ModelStateChecker(registry, "t/engine", MagicMock())

        for _ in range(3):
            with pytest.raises(ValueError, match="cannot load a LoRA adapter at runtime"):
                await registry.ensure_lora_loaded_async("t/engine", "org/legal-lora")
            with pytest.raises(HTTPException) as raised:
                await checker.ensure_lora_loaded("org/legal-lora", {"lora_id": "org/legal-lora"})
            assert raised.value.status_code == 400
            assert raised.value.headers is None
            assert registry.request_lora_load("t/engine", "org/legal-lora") is None

        assert not registry._background_tasks
        assert not loaded.loras
        assert not loaded.lora_failures

    @pytest.mark.parametrize("preformed", [False, True])
    async def test_a_batch_selecting_a_declared_source_fails_with_a_terminal_error(self, preformed: bool) -> None:
        adapter = _StartupOnlyEmbeddingAdapter("org/engine", lora_paths={"legal": "org/legal-lora"})
        registry, _ = _registry_serving(adapter, _engine_owned_lora_config())
        worker = ModelWorker(
            adapter, WorkerConfig(max_batch_wait_ms=1), model_name="t/engine", registry_callbacks=registry
        )
        submit = worker.submit_preformed if preformed else worker.submit
        await worker.start()
        try:
            future = await submit(
                [make_text_item([1], 0)], [Item(text="x")], ["dense"], options={"lora": "org/legal-lora"}
            )
            with pytest.raises(InvalidInputError):
                await asyncio.wait_for(future, 5)
        finally:
            await worker.stop()

        assert not registry._background_tasks


# =============================================================================
# LoRAs whose weights cannot change any module the serving forward calls
# =============================================================================


class _Dense(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dense = nn.Linear(4, 4)


class _PooledEncoder(nn.Module):
    """Serves ``output.dense(query(x))``; its ``pooler.dense`` is never called."""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(4, 4)
        self.output = _Dense()
        self.pooler = _Dense()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output.dense(torch.relu(self.query(x)))


def _pooled_encoder() -> _PooledEncoder:
    model = _PooledEncoder()
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator))
    return model


def _save_pooled_lora(path: Path, *, trained: set[str]) -> str:
    """Save a LoRA on every Linear whose ``lora_B`` is zero except on the ``trained`` modules."""
    model = get_peft_model(
        _pooled_encoder(),
        LoraConfig(r=2, target_modules=["query", "dense"], bias="none", init_lora_weights=False),
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name and not any(f".{module}.lora_B." in name for module in trained):
                parameter.zero_()
    model.save_pretrained(str(path))
    return str(path)


class PooledLoRAAdapter(MockAdapterWithLoRA):
    """PEFT mixin adapter whose forward calls ``query`` and ``output.dense``, never ``pooler.dense``."""

    fetch_lora = PEFTLoRAMixin.fetch_lora
    lora_called_module_names = frozenset({"query", "output.dense"})

    def load(self, device: str) -> None:
        self._device = device
        self._model = _pooled_encoder()


class TestLoraWithoutEffectRefused:
    """A LoRA that cannot change any called module is refused after PEFT attaches it, and detached."""

    def test_lora_trained_only_on_an_uncalled_module_is_refused(self, tmp_path: Path) -> None:
        lora = _save_pooled_lora(tmp_path / "pooler-only", trained={"pooler.dense"})
        adapter = PooledLoRAAdapter()
        adapter.load("cpu")
        base = adapter._model
        snapshot = _snapshot(base)

        with pytest.raises(ValueError, match=r"cannot change any output.*\['pooler\.dense'\]"):
            adapter.load_lora(lora)

        assert adapter._peft_model is None
        assert adapter._model is base
        assert not any(isinstance(module, BaseTunerLayer) for module in base.modules())
        assert _unchanged(base, snapshot)
        assert not adapter._loaded_loras

    def test_lora_with_one_trained_called_module_loads(self, tmp_path: Path) -> None:
        lora = _save_pooled_lora(tmp_path / "query-only", trained={"query"})
        adapter = PooledLoRAAdapter()
        adapter.load("cpu")
        expected = adapter._model(_probe())

        adapter.load_lora(lora)
        adapter.set_active_lora(lora)

        assert adapter._loaded_loras == {lora}
        assert not torch.equal(adapter._model(_probe()), expected)

    def test_untrained_lora_is_refused_without_a_called_set(self, tmp_path: Path) -> None:
        untrained = get_peft_model(_tiny_encoder(), LoraConfig(r=2, target_modules=["query"], bias="none"))
        untrained.save_pretrained(str(tmp_path / "untrained"))
        adapter = TinyLoRAAdapter()
        adapter.load("cpu")

        with pytest.raises(ValueError, match="cannot change any output"):
            adapter.load_lora(str(tmp_path / "untrained"))

        assert adapter._peft_model is None
        assert not adapter._loaded_loras

    def test_a_later_refused_lora_leaves_the_loaded_one_serving(self, tmp_path: Path) -> None:
        trained = _save_pooled_lora(tmp_path / "trained", trained={"query", "dense"})
        pooler_only = _save_pooled_lora(tmp_path / "pooler-only", trained={"pooler.dense"})
        adapter = PooledLoRAAdapter()
        adapter.load("cpu")
        adapter.load_lora(trained)
        adapter.set_active_lora(trained)
        expected = adapter._model(_probe())

        with pytest.raises(ValueError, match="cannot change any output"):
            adapter.load_lora(pooler_only)

        assert adapter._loaded_loras == {trained}
        assert set(adapter._peft_model.peft_config) == {adapter._get_peft_adapter_name(trained)}
        assert torch.equal(adapter._model(_probe()), expected)


class _Embedder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(5, 4)
        self.query = nn.Linear(4, 4)


class TestValidateLoraHasEffect:
    """Direct tests for validate_lora_has_effect on real PEFT layers."""

    @staticmethod
    def _attached(**config: Any) -> PeftModel:
        torch.manual_seed(0)
        return get_peft_model(_Embedder(), LoraConfig(r=2, bias="none", **config))

    def test_untrained_embedding_lora_is_refused(self) -> None:
        """PEFT zeroes an embedding LoRA's ``A`` factor, not its ``B``."""
        model = self._attached(target_modules=["emb"])
        with pytest.raises(ValueError, match="cannot change any output"):
            validate_lora_has_effect("org/lora", model, "default", None)

    def test_trained_embedding_lora_passes(self) -> None:
        validate_lora_has_effect(
            "org/lora", self._attached(target_modules=["emb"], init_lora_weights=False), "default", None
        )

    def test_lora_bias_changes_output_without_a_b_weight(self) -> None:
        model = self._attached(target_modules=["query"], lora_bias=True)
        with torch.no_grad():
            model.base_model.model.query.lora_B["default"].bias.fill_(1.0)
        validate_lora_has_effect("org/lora", model, "default", None)

    @pytest.mark.parametrize("target", ["query", "emb"])
    def test_zero_lora_alpha_is_refused_even_with_trained_factors(self, target: str) -> None:
        model = self._attached(target_modules=[target], lora_alpha=0, init_lora_weights=False)
        with pytest.raises(ValueError, match="cannot change any output"):
            validate_lora_has_effect("org/lora", model, "default", None)

    @pytest.mark.parametrize("target", ["query", "emb"])
    def test_nonzero_factors_whose_product_is_zero_are_refused(self, target: str) -> None:
        model = self._attached(target_modules=[target], init_lora_weights=False)
        layer = getattr(model.base_model.model, target)
        with torch.no_grad():
            if target == "query":
                down, up = layer.lora_A["default"].weight, layer.lora_B["default"].weight
            else:
                down, up = layer.lora_embedding_A["default"], layer.lora_embedding_B["default"]
            down.zero_()
            down[0, 0] = 1.0
            up.zero_()
            up[:, 1] = 1.0
        with pytest.raises(ValueError, match="cannot change any output"):
            validate_lora_has_effect("org/lora", model, "default", None)

    def test_update_the_float32_gram_form_rounds_to_zero_still_passes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("sie_server.adapters.peft_lora_mixin._PRODUCT_CHUNK_ELEMENTS", 4)
        model = self._attached(target_modules=["query"], init_lora_weights=False)
        layer = model.base_model.model.query
        with torch.no_grad():
            down, up = layer.lora_A["default"].weight, layer.lora_B["default"].weight
            down.zero_()
            down[0, 0], down[0, 1], down[1, 0] = 1.0, 2.0**-13, 1.0
            up.zero_()
            up[:, 0], up[:, 1] = 1.0, -1.0
        assert not (up @ (down @ down.T)).any()
        assert (up @ down).any()
        validate_lora_has_effect("org/lora", model, "default", None)

    def test_zero_lora_alpha_is_refused_with_a_lora_bias(self) -> None:
        model = self._attached(target_modules=["query"], lora_alpha=0, lora_bias=True)
        with torch.no_grad():
            model.base_model.model.query.lora_B["default"].bias.fill_(1.0)
        with pytest.raises(ValueError, match="cannot change any output"):
            validate_lora_has_effect("org/lora", model, "default", None)

    def test_dora_counts_as_changing_its_module(self) -> None:
        validate_lora_has_effect("org/lora", self._attached(target_modules=["query"], use_dora=True), "default", None)
