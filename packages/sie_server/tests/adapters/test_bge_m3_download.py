"""What the native BGE-M3 adapters fetch from the Hub for their ColBERT and sparse layers."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import pytest
import torch
from huggingface_hub.utils import filter_repo_objects, reset_sessions
from sie_server.adapters import bge_m3, bge_m3_flash
from sie_server.adapters.bge_m3 import BGEM3Adapter
from sie_server.adapters.bge_m3_flash import BGEM3FlashAdapter
from torch import nn

_REVISION = "a" * 40
_HIDDEN_SIZE = 4
_LAYER_FILES = {"colbert_linear.pt", "sparse_linear.pt"}
_REPO_FILES = [
    ".gitattributes",
    "1_Pooling/config.json",
    "README.md",
    "colbert_linear.pt",
    "config.json",
    "imgs/mkqa.jpg",
    "onnx/model.onnx",
    "onnx/model.onnx_data",
    "pytorch_model.bin",
    "sparse_linear.pt",
    "tokenizer.json",
]

_ADAPTERS = pytest.mark.parametrize(
    ("module", "adapter_class"), [(bge_m3, BGEM3Adapter), (bge_m3_flash, BGEM3FlashAdapter)]
)


def _write_files(directory: Path, names: list[str]) -> dict[str, nn.Linear]:
    layers = {
        "colbert_linear.pt": nn.Linear(_HIDDEN_SIZE, _HIDDEN_SIZE),
        "sparse_linear.pt": nn.Linear(_HIDDEN_SIZE, 1),
    }
    for name in names:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name in layers:
            torch.save(layers[name].state_dict(), path)
        else:
            path.write_bytes(b"")
    return layers


def _load_layers(adapter_class: type, model: str) -> Any:
    adapter = adapter_class(model, revision=_REVISION)
    adapter._model = SimpleNamespace(config=SimpleNamespace(hidden_size=_HIDDEN_SIZE))
    adapter._load_linear_layers(model, torch.float32, "cpu")
    return adapter


def _assert_layers(adapter: Any, layers: dict[str, nn.Linear]) -> None:
    assert torch.equal(adapter._colbert_linear.weight, layers["colbert_linear.pt"].weight)
    assert torch.equal(adapter._sparse_linear.weight, layers["sparse_linear.pt"].weight)


@_ADAPTERS
def test_hub_download_takes_only_the_two_layer_files(
    module: Any, adapter_class: type, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested: dict[str, Any] = {}
    layers: dict[str, nn.Linear] = {}

    def hub(repo_id: str, *, revision: str | None = None, **filters: Any) -> str:
        requested.update(repo_id=repo_id, revision=revision)
        layers.update(_write_files(tmp_path, list(filter_repo_objects(_REPO_FILES, **filters))))
        return str(tmp_path)

    monkeypatch.setattr(module, "snapshot_download", hub)

    adapter = _load_layers(adapter_class, "BAAI/bge-m3")

    assert requested == {"repo_id": "BAAI/bge-m3", "revision": _REVISION}
    assert {path.name for path in tmp_path.rglob("*") if path.is_file()} == _LAYER_FILES
    _assert_layers(adapter, layers)


@_ADAPTERS
def test_offline_load_reads_the_layers_from_a_filled_cache(
    module: Any, adapter_class: type, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layers = _write_files(tmp_path / "models--BAAI--bge-m3" / "snapshots" / _REVISION, _REPO_FILES)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)

    # A session keeps the offline flag that it was created with.
    reset_sessions()
    try:
        _assert_layers(_load_layers(adapter_class, "BAAI/bge-m3"), layers)
    finally:
        reset_sessions()


@_ADAPTERS
def test_local_folder_needs_no_hub(
    module: Any, adapter_class: type, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layers = _write_files(tmp_path, sorted(_LAYER_FILES))

    def no_hub(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("a local folder must not reach the Hub")

    monkeypatch.setattr(module, "snapshot_download", no_hub)

    _assert_layers(_load_layers(adapter_class, str(tmp_path)), layers)


@pytest.mark.parametrize("entry_point", ["sie_server.cli", "sie_server.main"])
@pytest.mark.parametrize(("exported", "effective"), [(None, "true"), ("false", "false")])
def test_server_start_turns_off_the_background_safetensors_copy(
    entry_point: str, exported: str | None, effective: str
) -> None:
    name = "DISABLE_SAFETENSORS_CONVERSION"
    environment = {key: value for key, value in os.environ.items() if key != name}
    if exported is not None:
        environment[name] = exported

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", f"import os, {entry_point}; print(os.environ.get({name!r}))"],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.splitlines()[-1] == effective
