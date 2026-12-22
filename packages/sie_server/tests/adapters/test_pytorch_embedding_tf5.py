from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from sie_server.adapters.pytorch_embedding_tf5.adapter import PyTorchEmbeddingTF5Adapter

BUNDLES = Path(__file__).resolve().parents[2] / "bundles"
MODULE = "sie_server.adapters.pytorch_embedding_tf5.adapter"
REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"


def _loaded(adapter: PyTorchEmbeddingTF5Adapter) -> MagicMock:
    model = MagicMock()
    model.config = SimpleNamespace(hidden_size=8)
    model.to.return_value = model
    with (
        patch("sie_server.adapters.pytorch_embedding.adapter.AutoTokenizer"),
        patch("sie_server.adapters.pytorch_embedding.adapter.AutoModel") as auto_model,
    ):
        auto_model.from_pretrained.return_value = model
        adapter.load("cpu")
    return auto_model


def test_only_the_transformers5_bundle_serves_it() -> None:
    serving = {
        path.stem for path in BUNDLES.glob("*.yaml") if MODULE in (yaml.safe_load(path.read_text())["adapters"] or [])
    }
    assert serving == {"transformers5"}


def test_existing_pytorch_embedding_models_stay_on_the_default_bundle() -> None:
    transformers5 = yaml.safe_load((BUNDLES / "transformers5.yaml").read_text())
    assert "sie_server.adapters.pytorch_embedding.adapter" not in transformers5["adapters"]


def test_checkpoint_code_is_not_trusted_by_default() -> None:
    auto_model = _loaded(PyTorchEmbeddingTF5Adapter("org/model"))
    assert auto_model.from_pretrained.call_args.kwargs["trust_remote_code"] is False


@pytest.mark.parametrize("revision", [None, "main", "v1"])
def test_checkpoint_code_needs_an_immutable_revision(revision: str | None) -> None:
    adapter = PyTorchEmbeddingTF5Adapter("org/model", trust_remote_code=True, revision=revision)
    with (
        patch("sie_server.adapters.pytorch_embedding.adapter.AutoModel") as auto_model,
        pytest.raises(ValueError, match="immutable 40-character revision"),
    ):
        adapter.load("cpu")
    auto_model.from_pretrained.assert_not_called()


def test_checkpoint_code_loads_from_a_pinned_revision() -> None:
    auto_model = _loaded(PyTorchEmbeddingTF5Adapter("org/model", trust_remote_code=True, revision=REVISION))
    assert auto_model.from_pretrained.call_args.kwargs["trust_remote_code"] is True
    assert auto_model.from_pretrained.call_args.kwargs["revision"] == REVISION


def test_checkpoint_code_loads_from_a_local_path(tmp_path: Path) -> None:
    auto_model = _loaded(PyTorchEmbeddingTF5Adapter(tmp_path, trust_remote_code=True))
    assert auto_model.from_pretrained.call_args.kwargs["trust_remote_code"] is True
