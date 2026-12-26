from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sie_server.adapters.sentence_transformer import SentenceTransformerDenseAdapter
from sie_server.adapters.sglang.generation import SGLangGenerationAdapter
from sie_server.adapters.sglang_vision_extract.adapter import SGLangVisionExtractAdapter
from sie_server.config.model import EmbeddingDim, EncodeTask, ModelConfig, ProfileConfig, Tasks
from sie_server.core.load_errors import ModelConfigurationError
from sie_server.core.registry import ModelRegistry


def _config(loadtime: dict[str, Any]) -> ModelConfig:
    return ModelConfig(
        sie_id="org/generator",
        hf_id="org/generator",
        tasks=Tasks(encode=EncodeTask(dense=EmbeddingDim(dim=8))),
        profiles={
            "default": ProfileConfig(
                adapter_path="sie_server.adapters.sglang.generation:SGLangGenerationAdapter",
                max_batch_tokens=8192,
                adapter_options={"loadtime": loadtime},
            )
        },
    )


def _registry(loadtime: dict[str, Any]) -> tuple[ModelRegistry, MagicMock, AsyncMock]:
    registry = ModelRegistry()
    registry.add_config(_config(loadtime))
    download, download_async = (
        MagicMock(side_effect=_ReachedDownloadError),
        AsyncMock(side_effect=_ReachedDownloadError),
    )
    registry._loader.ensure_weights_cached = download  # type: ignore[method-assign]
    registry._loader.ensure_weights_cached_async = download_async  # type: ignore[method-assign]
    return registry, download, download_async


class _ReachedDownloadError(Exception):
    """The registry reached the download."""


def test_a_mac_refuses_a_model_without_an_mlx_copy_before_the_download() -> None:
    registry, download, _ = _registry({})

    with pytest.raises(ModelConfigurationError, match=r"On a Mac use Qwen/Qwen3\.5-4B"):
        registry.load("org/generator", "mps")

    download.assert_not_called()


async def test_an_async_load_refuses_it_before_the_download_too() -> None:
    registry, _, download = _registry({})

    with pytest.raises(ModelConfigurationError, match=r"On a Mac use Qwen/Qwen3\.5-4B"):
        await registry.load_async("org/generator", "mps")

    download.assert_not_awaited()


def test_a_model_with_an_mlx_copy_reaches_the_download() -> None:
    registry, _, _ = _registry({"mlx_repo": "org/generator-4bit"})

    with pytest.raises(_ReachedDownloadError):
        registry.load("org/generator", "mps")


async def test_an_async_load_with_an_mlx_copy_reaches_the_download() -> None:
    registry, _, _ = _registry({"mlx_repo": "org/generator-4bit"})

    with pytest.raises(_ReachedDownloadError):
        await registry.load_async("org/generator", "mps")


def test_a_cuda_device_needs_no_mlx_copy() -> None:
    SGLangGenerationAdapter.reject_unservable_device("cuda:0", {}, model_name="org/generator")
    SGLangVisionExtractAdapter.reject_unservable_device("cuda:0", {}, model_name="org/ocr")


def test_an_mlx_copy_does_not_open_the_ocr_profile() -> None:
    with pytest.raises(ModelConfigurationError, match="needs an NVIDIA GPU"):
        SGLangVisionExtractAdapter.reject_unservable_device("mps", {"mlx_repo": "org/ocr-4bit"}, model_name="org/ocr")


def test_other_adapters_accept_every_device() -> None:
    SentenceTransformerDenseAdapter.reject_unservable_device("mps", {}, model_name="org/embed")


def test_a_custom_adapter_file_does_not_run_before_the_download(tmp_path: Path) -> None:
    (tmp_path / "adapter.py").write_text("raise RuntimeError('the file ran')")
    config = _config({})
    config.profiles["default"].adapter_path = "adapter.py:CustomAdapter"
    registry = ModelRegistry()
    registry.add_config(config, tmp_path)
    registry._loader.ensure_weights_cached = MagicMock(side_effect=_ReachedDownloadError)  # type: ignore[method-assign]

    with pytest.raises(_ReachedDownloadError):
        registry.load("org/generator", "mps")
