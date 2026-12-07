from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml
from sie_server.adapters.sentence_transformer_tf5.adapter import SentenceTransformerTF5DenseAdapter
from sie_server.types.inputs import Item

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
