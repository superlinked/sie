"""The page adapters compute MUVERA on the model's device, as the postprocessor would on the host."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from sie_server.adapters.colpali import ColPaliAdapter
from sie_server.adapters.colqwen2 import ColQwen2Adapter
from sie_server.adapters.colqwen3 import ColQwen3Adapter
from sie_server.adapters.colsmol import ColSmolAdapter
from sie_server.core.inference_output import EncodeOutput
from sie_server.core.postprocessor import MuveraPostprocessor
from sie_server.types.inputs import Item

_DIM = 16

# A page-model variant (identity projection, Count Sketch) and a projected,
# centered, normalized one.
_MUVERA_VARIANTS: dict[str, dict[str, Any]] = {
    "identity-sketch": {"num_repetitions": 4, "num_simhash_projections": 3, "final_projection_dim": 256},
    "ams-centered-normalized": {
        "num_repetitions": 4,
        "num_simhash_projections": 3,
        "projection_dim": 8,
        "final_projection_dim": None,
        "center_tokens": True,
        "normalize": True,
    },
}


def _tokens(seed: int, count: int) -> torch.Tensor:
    """Token vectors that are neither unit length nor centered."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(count, _DIM, generator=generator) * 2 + 0.3


def _process(*, text: list[str] | None = None, images: list[Any] | None = None, **_: Any) -> dict[str, torch.Tensor]:
    """A processor whose image "pixels" are the images' seeds and whose text ids are character codes."""
    if images is not None:
        seeds = [image[0] if isinstance(image, list) else image for image in images]
        return {
            "input_ids": torch.zeros((len(seeds), 1), dtype=torch.long),
            "pixel_values": torch.tensor([[float(seed)] for seed in seeds]),
            "image_grid_thw": torch.ones((len(seeds), 3), dtype=torch.long),
        }
    assert text is not None
    return {"input_ids": torch.tensor([[ord(c) for c in text[0]]], dtype=torch.long).reshape(1, -1)}


def _forward(**batch: Any) -> torch.Tensor:
    """Pages of different lengths, right-padded with zero rows as the models mask them; text a row per id."""
    if "pixel_values" in batch:
        pixels = batch["pixel_values"]
        seeds = [int(seed) for seed in pixels.reshape(len(pixels), -1)[:, 0].tolist()]
        pages = [_tokens(seed, 2 + seed % 5) for seed in seeds]
        out = torch.zeros(len(pages), max(len(page) for page in pages), _DIM)
        for i, page in enumerate(pages):
            out[i, : len(page)] = page
        return out
    ids = batch["input_ids"][0]
    return _tokens(int(ids.sum()), len(ids)).unsqueeze(0)


def _with_embeddings(**batch: Any) -> SimpleNamespace:
    return SimpleNamespace(embeddings=_forward(**batch))


_ADAPTERS: dict[str, tuple[type[Any], str, Any]] = {
    "colpali": (ColPaliAdapter, "vidore/colpali-v1.3-hf", _with_embeddings),
    "colqwen2": (ColQwen2Adapter, "vidore/colqwen2.5-v0.2", _forward),
    "colqwen3": (ColQwen3Adapter, "TomoroAI/tomoro-colqwen3-embed-4b", _with_embeddings),
    "colsmol": (ColSmolAdapter, "vidore/colSmol-256M", _forward),
}


def _make(name: str, variant: str) -> tuple[Any, MuveraPostprocessor]:
    cls, model_id, forward = _ADAPTERS[name]
    adapter = cls(model_id, token_dim=_DIM, muvera_config=_MUVERA_VARIANTS[variant])
    adapter._device = "cpu"
    adapter._multivector_dim = _DIM
    adapter._processor = _process
    adapter._model = forward
    adapter._load_images = lambda item: [image["data"][0] for image in item.images]
    muvera = adapter.get_postprocessors()["muvera"]
    return adapter, muvera


def _page(seed: int) -> dict[str, bytes]:
    return {"data": bytes([seed])}


def _assert_matches_postprocessor(output: EncodeOutput, muvera: MuveraPostprocessor, *, is_query: bool) -> None:
    assert output.multivector is not None
    assert output.dense is not None
    assert output.dense.shape == (len(output.multivector), muvera.target_dim)
    assert output.dense_dim == muvera.target_dim
    reference = EncodeOutput(multivector=[vector.copy() for vector in output.multivector])
    muvera.transform(reference, is_query=is_query)
    assert reference.dense is not None
    np.testing.assert_allclose(output.dense, reference.dense, rtol=1e-5, atol=1e-6)


_QUERIES = [Item(text="where is the table"), Item(text=""), Item(text="x")]
_DOCUMENTS = [Item(images=[_page(7)]), Item(text="a text page"), Item(images=[_page(3)]), Item(images=[_page(9)])]


@pytest.mark.parametrize("variant", sorted(_MUVERA_VARIANTS))
@pytest.mark.parametrize("name", sorted(_ADAPTERS))
class TestDenseMatchesThePostprocessor:
    def test_queries(self, name: str, variant: str) -> None:
        adapter, muvera = _make(name, variant)
        output = adapter.encode(_QUERIES, ["multivector"], is_query=True, options={"muvera": {}})
        _assert_matches_postprocessor(output, muvera, is_query=True)
        if name in ("colpali", "colqwen3"):
            # No query augmentation tokens: the empty query has no tokens.
            assert not output.dense[1].any()

    def test_documents_of_mixed_lengths(self, name: str, variant: str) -> None:
        adapter, muvera = _make(name, variant)
        output = adapter.encode(_DOCUMENTS, ["multivector"], options={"muvera": {}})
        _assert_matches_postprocessor(output, muvera, is_query=False)

    def test_without_muvera_the_postprocessor_encodes(self, name: str, variant: str) -> None:
        adapter, _ = _make(name, variant)
        assert adapter.encode(_DOCUMENTS, ["multivector"]).dense is None
        assert adapter.encode(_DOCUMENTS, ["multivector"], options={"muvera": None}).dense is None


@pytest.mark.parametrize("name", ["colqwen2", "colqwen3", "colsmol"])
def test_a_multi_page_item_leaves_muvera_to_the_postprocessor(name: str) -> None:
    adapter, _ = _make(name, "identity-sketch")
    items = [Item(images=[_page(4), _page(6)]), Item(images=[_page(5)])]
    assert adapter.encode(items, ["multivector"], options={"muvera": {}}).dense is None


def test_a_colpali_multi_page_item_matches_the_postprocessor() -> None:
    adapter, muvera = _make("colpali", "identity-sketch")
    items = [Item(images=[_page(4), _page(6)]), Item(images=[_page(5)])]
    output = adapter.encode(items, ["multivector"], options={"muvera": {}})
    _assert_matches_postprocessor(output, muvera, is_query=False)


@pytest.mark.parametrize("variant", sorted(_MUVERA_VARIANTS))
def test_colpali_prepared_pages_match_the_postprocessor(variant: str) -> None:
    adapter, muvera = _make("colpali", variant)
    adapter._cached_input_ids = torch.zeros((1, 3), dtype=torch.long)
    adapter._cached_attention_mask = torch.ones((1, 3), dtype=torch.long)
    prepared = [
        SimpleNamespace(payload=SimpleNamespace(pixel_values=torch.full((1, 1, 1), float(seed)))) for seed in (8, 2, 6)
    ]
    items = [Item(images=[_page(seed)]) for seed in (8, 2, 6)]
    output = adapter.encode(items, ["multivector"], prepared_items=prepared, options={"muvera": {}})
    _assert_matches_postprocessor(output, muvera, is_query=False)
