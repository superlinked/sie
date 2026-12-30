import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from huggingface_hub.utils import tqdm as hf_tqdm
from sie_server.config.model import EmbeddingDim, EncodeTask, ModelConfig, ProfileConfig, Tasks
from sie_server.core.model_loader import ModelLoader
from sie_server.core.postprocessor_registry import PostprocessorRegistry
from sie_server.core.preprocessor_registry import PreprocessorRegistry
from tqdm.contrib.concurrent import thread_map

_WAIT_S = 10


def _config(name: str) -> ModelConfig:
    return ModelConfig(
        sie_id=name,
        hf_id=name,
        tasks=Tasks(encode=EncodeTask(dense=EmbeddingDim(dim=8))),
        profiles={"default": ProfileConfig(adapter_path="mod:Cls", max_batch_tokens=8)},
    )


async def test_a_download_survives_the_end_of_an_earlier_one(monkeypatch: pytest.MonkeyPatch) -> None:
    # A fresh process: no progress bar has created a lock yet.
    for cls in hf_tqdm.__mro__:
        if "_lock" in vars(cls):
            monkeypatch.delattr(cls, "_lock")

    first_runs, second_runs, first_ended = threading.Event(), threading.Event(), threading.Event()

    def fetch_first(_file: str) -> None:
        first_runs.set()
        assert second_runs.wait(_WAIT_S)

    def fetch_second(_file: str) -> None:
        second_runs.set()
        assert first_ended.wait(_WAIT_S)

    def download(model_id: str, *_args: object, **_kwargs: object) -> Path:
        # ``snapshot_download`` fetches the files of a repository like this.
        if model_id == "acme/first":
            thread_map(fetch_first, ["weights"], tqdm_class=hf_tqdm)
            first_ended.set()
        else:
            assert first_runs.wait(_WAIT_S)
            thread_map(fetch_second, ["weights"], tqdm_class=hf_tqdm)
        return Path("/cache") / model_id

    monkeypatch.setattr("sie_sdk.cache.get_cache_config", MagicMock())
    monkeypatch.setattr("sie_sdk.cache.ensure_model_cached", download)

    with ThreadPoolExecutor(max_workers=1) as cpu_pool:
        loader = ModelLoader(
            preprocessor_registry=PreprocessorRegistry(),
            postprocessor_registry=PostprocessorRegistry(cpu_pool),
            all_configs={},
        )
        try:
            await asyncio.gather(
                *(loader.ensure_weights_cached_async(name, _config(name)) for name in ("acme/first", "acme/second"))
            )
        finally:
            loader.shutdown()
