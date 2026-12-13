from __future__ import annotations

import json
import socket
import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import huggingface_hub
import huggingface_hub.constants
import numpy as np
import pytest
import yaml
from sie_server.adapters.sentence_transformer import SentenceTransformerDenseAdapter
from sie_server.adapters.sentence_transformer_tf5.adapter import SentenceTransformerTF5DenseAdapter
from sie_server.types.inputs import Item
from transformers import dynamic_module_utils

BUNDLES = Path(__file__).resolve().parents[2] / "bundles"
MODULE = "sie_server.adapters.sentence_transformer_tf5.adapter"
REVISION = "88b959f6b49424e5a3fd9fd5f776f52de5e0a037"
_ST_CLASS = "sie_server.adapters.sentence_transformer.SentenceTransformer"
_LOADER = "sie_server.adapters.sentence_transformer.load_sentence_transformer"


def test_only_the_transformers5_bundle_serves_it() -> None:
    serving = {
        path.stem for path in BUNDLES.glob("*.yaml") if MODULE in (yaml.safe_load(path.read_text())["adapters"] or [])
    }
    assert serving == {"transformers5"}


def test_existing_sentence_transformer_models_stay_on_the_default_bundle() -> None:
    transformers5 = yaml.safe_load((BUNDLES / "transformers5.yaml").read_text())
    assert "sie_server.adapters.sentence_transformer" not in transformers5["adapters"]


def test_checkpoint_code_is_not_trusted_by_default() -> None:
    with patch(_LOADER) as load:
        SentenceTransformerTF5DenseAdapter("org/model").load("cpu")
    assert load.call_args.kwargs["trust_remote_code"] is False


@pytest.mark.parametrize("revision", [None, "main", "v1"])
def test_checkpoint_code_needs_an_immutable_revision(revision: str | None) -> None:
    adapter = SentenceTransformerTF5DenseAdapter("org/model", trust_remote_code=True, revision=revision)
    with patch(_LOADER) as load, pytest.raises(ValueError, match="immutable 40-character revision"):
        adapter.load("cpu")
    load.assert_not_called()


def test_checkpoint_code_loads_from_a_pinned_revision() -> None:
    with patch(_LOADER) as load:
        SentenceTransformerTF5DenseAdapter("org/model", trust_remote_code=True, revision=REVISION).load("cpu")
    assert load.call_args.kwargs["trust_remote_code"] is True
    assert load.call_args.kwargs["revision"] == REVISION


def test_checkpoint_code_loads_from_a_local_path(tmp_path: Path) -> None:
    with patch(_LOADER) as load:
        SentenceTransformerTF5DenseAdapter(tmp_path, trust_remote_code=True).load("cpu")
    assert load.call_args.kwargs["trust_remote_code"] is True


@pytest.mark.parametrize("adapter_class", [SentenceTransformerDenseAdapter, SentenceTransformerTF5DenseAdapter])
def test_offline_cached_custom_module_never_lists_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adapter_class
):
    cache = tmp_path / "hub"
    snapshot = cache / "models--example--offline-model" / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    module_name = "modeling_fixture_" + uuid.uuid4().hex
    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", str(tmp_path / "modules"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    (snapshot / "config_sentence_transformers.json").write_text(json.dumps({"model_type": "SentenceTransformer"}))
    (snapshot / "modules.json").write_text(
        json.dumps([{"idx": 0, "name": "0", "path": "", "type": module_name + ".LocalSnapshotModule"}])
    )
    observed = tmp_path / "load-arguments.json"
    (snapshot / (module_name + ".py")).write_text(
        "import json\n"
        "import torch\n"
        "from pathlib import Path\n"
        "from huggingface_hub import snapshot_download\n"
        "class LocalSnapshotModule(torch.nn.Module):\n"
        "    @classmethod\n"
        "    def load(cls, model_name_or_path, subfolder='', token=None, cache_folder=None,\n"
        "             revision=None, local_files_only=False, model_kwargs=None, **kwargs):\n"
        f"        Path({str(observed)!r}).write_text(json.dumps([model_name_or_path, revision, local_files_only]))\n"
        "        root = Path(model_name_or_path)\n"
        "        if not root.is_dir():\n"
        "            root = Path(snapshot_download(model_name_or_path, revision=revision, token=token,\n"
        "                                          cache_dir=cache_folder, local_files_only=local_files_only))\n"
        "        return cls()\n"
        "    def get_embedding_dimension(self):\n"
        "        return 8\n"
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", str(cache))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(socket.socket, "connect", lambda *_args, **_kwargs: pytest.fail("network access is forbidden"))
    tree_calls = []
    original_tree = huggingface_hub.HfApi.list_repo_tree

    def list_tree(*args, **kwargs):
        tree_calls.append(True)
        return original_tree(*args, **kwargs)

    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_tree", list_tree)
    adapter = adapter_class("example/offline-model", trust_remote_code=True, revision=REVISION)
    try:
        adapter.load("cpu")
        assert adapter._dense_dim == 8
        assert json.loads(observed.read_text()) == ["example/offline-model", REVISION, True]
        assert tree_calls == []
    finally:
        adapter.unload()


@pytest.mark.parametrize(("is_query", "prompt_name"), [(True, "query"), (False, "document")])
@patch(_ST_CLASS)
def test_encode_uses_the_checkpoint_prompts(st_class: MagicMock, is_query: bool, prompt_name: str) -> None:
    model = st_class.return_value
    model.get_embedding_dimension.return_value = 8
    model.prompts = {"query": "Query: ", "document": ""}
    model.encode.return_value = np.ones((1, 8), dtype=np.float32)
    adapter = SentenceTransformerTF5DenseAdapter("org/model", trust_remote_code=True, revision=REVISION)
    adapter.load("cpu")

    output = adapter.encode([Item(text="Wohnung anmelden")], ["dense"], is_query=is_query)

    assert output.dense is not None
    assert output.dense.shape == (1, 8)
    assert model.encode.call_args.kwargs["prompt_name"] == prompt_name
