"""The text ColBERT adapters compute MUVERA on the model's device, as the postprocessor would on the host."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from sie_server.adapters.colbert import ColBERTAdapter
from sie_server.adapters.colbert_rotary_flash import ColBERTRotaryFlashAdapter
from sie_server.core.inference_output import EncodeOutput
from sie_server.core.postprocessor import MuveraPostprocessor
from sie_server.types.inputs import Item
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from .test_colbert_modernbert_flash_batch_invariance import _adapter as _modernbert_adapter
from .test_colbert_modernbert_flash_batch_invariance import reference_flash  # autouse fixture

_HIDDEN = 12
_TOKEN_DIM = 8
_WORDS = ["the", "a", "drug", "trial", "dose", "cell", "gene", "risk", "study", "protein"]

# The text ColBERT variant (AMS projection to 8, no sketch), and a centered,
# normalized one with a final Count Sketch.
_MUVERA_VARIANTS: dict[str, dict[str, Any]] = {
    "ams8": {"num_repetitions": 6, "num_simhash_projections": 3, "projection_dim": 8, "final_projection_dim": None},
    "identity-sketch-centered-normalized": {
        "num_repetitions": 4,
        "num_simhash_projections": 3,
        "final_projection_dim": 128,
        "center_tokens": True,
        "normalize": True,
    },
}

_QUERIES = ["drug trial", "a", "the protein gene risk study dose cell"]
# Rows of different lengths, punctuation the document skiplist drops, and a
# document with no token left once special tokens and punctuation are dropped.
_DOCUMENTS = ["the drug trial , dose .", ". ,", "cell", "a gene study of protein risk , the dose of the drug ."]


def _bert_tokenizer() -> PreTrainedTokenizerFast:
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab = {token: index for index, token in enumerate([*specials, *_WORDS, ".", ","])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))  # noqa: S106 -- a vocabulary entry, not a secret
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",  # noqa: S106
        unk_token="[UNK]",  # noqa: S106
        cls_token="[CLS]",  # noqa: S106
        sep_token="[SEP]",  # noqa: S106
        mask_token="[MASK]",  # noqa: S106
    )


def _table() -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(len(_WORDS) + 7, _HIDDEN, generator=generator)


def _positions(count: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randn(64, _HIDDEN, generator=generator)[:count] * 0.5


def _projection() -> torch.nn.Linear:
    torch.manual_seed(2)
    return torch.nn.Linear(_HIDDEN, _TOKEN_DIM)


def _skiplist(tokenizer: PreTrainedTokenizerFast) -> set[int]:
    return {tokenizer.convert_tokens_to_ids(token) for token in (".", ",")}


def _colbert(*, flash: bool, expansion: bool, variant: str) -> ColBERTAdapter:
    """ColBERT with its encoder replaced by token and position lookups; split, filter and head are real."""
    adapter = ColBERTAdapter(
        "test-model", token_dim=_TOKEN_DIM, query_max_length=12, muvera_config=_MUVERA_VARIANTS[variant]
    )
    tokenizer = _bert_tokenizer()
    table = _table()
    adapter._tokenizer = tokenizer
    adapter._device = "cpu"
    adapter._linear = _projection()
    adapter._actual_token_dim = _TOKEN_DIM
    adapter._doc_skiplist_ids = _skiplist(tokenizer)
    adapter._expansion_token_id = tokenizer.mask_token_id if expansion else None
    if flash:
        adapter._is_cuda, adapter._native_mode = True, False
        adapter._model = SimpleNamespace()
        adapter._run_embeddings = lambda input_ids, position_ids: table[input_ids] + _positions(64)[position_ids]
        adapter._run_transformer_flash = lambda hidden, *_args, **_kwargs: hidden
    else:

        def forward(input_ids: torch.Tensor, **_: Any) -> SimpleNamespace:
            return SimpleNamespace(last_hidden_state=table[input_ids] + _positions(input_ids.shape[1]))

        adapter._model = forward
    return adapter


def _rotary(*, expansion: bool, variant: str) -> ColBERTRotaryFlashAdapter:
    adapter = ColBERTRotaryFlashAdapter(
        "test-model", token_dim=_TOKEN_DIM, query_max_length=12, muvera_config=_MUVERA_VARIANTS[variant]
    )
    tokenizer = _bert_tokenizer()
    table = _table()
    adapter._tokenizer = tokenizer
    adapter._device = "cpu"
    adapter._model = SimpleNamespace()
    adapter._linear = _projection()
    adapter._doc_skiplist_ids = _skiplist(tokenizer)
    adapter._query_prefix_id = adapter._doc_prefix_id = None
    adapter._expansion_token_id = tokenizer.mask_token_id if expansion else None
    adapter._run_embeddings = lambda input_ids: table[input_ids]
    adapter._compute_rope = lambda position_ids: (position_ids, position_ids)
    adapter._run_transformer_flash = lambda hidden, _cu, _max, _total, cos, _sin: hidden + _positions(64)[cos]
    return adapter


def _modernbert(*, expansion: bool, variant: str) -> Any:
    assert not expansion
    adapter = _modernbert_adapter("modernbert-base")
    adapter._muvera_config = _MUVERA_VARIANTS[variant]
    return adapter


_ADAPTERS = {
    "colbert-native": lambda **kwargs: _colbert(flash=False, **kwargs),
    "colbert-flash": lambda **kwargs: _colbert(flash=True, **kwargs),
    "rotary-flash": _rotary,
    "modernbert-flash": _modernbert,
}
_EXPANDING = ["colbert-native", "colbert-flash", "rotary-flash"]


def _make(name: str, variant: str, *, expansion: bool = False) -> tuple[Any, MuveraPostprocessor]:
    adapter = _ADAPTERS[name](expansion=expansion, variant=variant)
    return adapter, adapter.get_postprocessors()["muvera"]


def _encode(adapter: Any, texts: list[str], *, is_query: bool, options: dict[str, Any] | None) -> EncodeOutput:
    return adapter.encode([Item(text=text) for text in texts], ["multivector"], is_query=is_query, options=options)


def _assert_matches_postprocessor(output: EncodeOutput, muvera: MuveraPostprocessor, *, is_query: bool) -> None:
    assert output.multivector is not None
    assert output.dense is not None
    assert output.dense.shape == (len(output.multivector), muvera.target_dim)
    assert output.dense_dim == muvera.target_dim
    reference = EncodeOutput(multivector=[vector.copy() for vector in output.multivector])
    muvera.transform(reference, is_query=is_query)
    assert reference.dense is not None
    np.testing.assert_allclose(output.dense, reference.dense, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("variant", sorted(_MUVERA_VARIANTS))
@pytest.mark.parametrize("name", sorted(_ADAPTERS))
class TestDenseMatchesThePostprocessor:
    def test_queries(self, name: str, variant: str) -> None:
        adapter, muvera = _make(name, variant)
        output = _encode(adapter, _QUERIES, is_query=True, options={"muvera": {}})
        _assert_matches_postprocessor(output, muvera, is_query=True)

    def test_documents_of_mixed_lengths(self, name: str, variant: str) -> None:
        adapter, muvera = _make(name, variant)
        output = _encode(adapter, _DOCUMENTS, is_query=False, options={"muvera": {}})
        _assert_matches_postprocessor(output, muvera, is_query=False)
        assert output.multivector is not None
        if name != "modernbert-flash":
            # Only special tokens and punctuation: nothing to encode.
            assert len(output.multivector[1]) == 0
            assert not output.dense[1].any()

    def test_without_muvera_the_postprocessor_encodes(self, name: str, variant: str) -> None:
        adapter, _ = _make(name, variant)
        assert _encode(adapter, _DOCUMENTS, is_query=False, options=None).dense is None
        assert _encode(adapter, _DOCUMENTS, is_query=False, options={"muvera": None}).dense is None


@pytest.mark.parametrize("variant", sorted(_MUVERA_VARIANTS))
@pytest.mark.parametrize("name", _EXPANDING)
def test_expanded_queries_match_the_postprocessor(name: str, variant: str) -> None:
    adapter, muvera = _make(name, variant, expansion=True)
    output = _encode(adapter, _QUERIES, is_query=True, options={"muvera": {}})
    assert output.multivector is not None
    # Every query is padded to the same length with expansion tokens, which are kept.
    assert len({len(vectors) for vectors in output.multivector}) == 1
    _assert_matches_postprocessor(output, muvera, is_query=True)


@pytest.mark.parametrize("name", sorted(_ADAPTERS))
def test_scoring_does_not_encode_muvera(name: str) -> None:
    adapter, muvera = _make(name, "ams8")
    documents = [Item(text=text) for text in _DOCUMENTS]
    expected = adapter.score(Item(text=_QUERIES[0]), documents)

    with patch.object(muvera, "encode_device", wraps=muvera.encode_device) as encode_device:
        scores = adapter.score(Item(text=_QUERIES[0]), documents, options={"muvera": {}})
        pairs = adapter.score_pairs([Item(text=_QUERIES[0])] * len(documents), documents, options={"muvera": {}})

    encode_device.assert_not_called()
    np.testing.assert_array_equal(scores, expected)
    np.testing.assert_array_equal(pairs.scores, expected)


def test_scoring_ignores_muvera_sized_for_another_token_width() -> None:
    """Without a projection, the output keeps the hidden width; MUVERA is built for ``token_dim``."""
    adapter = _colbert(flash=False, expansion=False, variant="ams8")
    adapter._linear = None
    adapter._actual_token_dim = _HIDDEN
    adapter.get_postprocessors()
    documents = [Item(text=text) for text in _DOCUMENTS]

    scores = adapter.score(Item(text=_QUERIES[0]), documents, options={"muvera": {}})

    np.testing.assert_array_equal(scores, adapter.score(Item(text=_QUERIES[0]), documents))
