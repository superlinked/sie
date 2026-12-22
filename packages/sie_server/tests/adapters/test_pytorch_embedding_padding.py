"""A row's embedding does not depend on the batch it is padded into.

The profile's pooling is a runtime option, but the tokenizer's padding side is
fixed when the adapter loads. A tiny random ModernBERT checkpoint is saved to
disk and loaded through ``PyTorchEmbeddingAdapter.load``, as the catalog does.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from sie_server.adapters.pytorch_embedding.adapter import PyTorchEmbeddingAdapter
from sie_server.types.inputs import Item
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

WORDS = ["the", "red", "planet", "has", "two", "small", "moons", "mars"]
SHORT = "mars"
LONG = "the red planet has two small moons"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("tiny-modernbert")
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4}
    vocab.update({word: index + 5 for index, word in enumerate(WORDS)})
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))  # noqa: S106 -- a vocabulary entry, not a secret
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",  # noqa: S106
        unk_token="[UNK]",  # noqa: S106
        cls_token="[CLS]",  # noqa: S106
        sep_token="[SEP]",  # noqa: S106
        mask_token="[MASK]",  # noqa: S106
        model_input_names=["input_ids", "attention_mask"],
    ).save_pretrained(directory)
    torch.manual_seed(0)
    config = ModernBertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        cls_token_id=2,
        sep_token_id=3,
    )
    ModernBertModel(config).eval().save_pretrained(directory)
    return directory


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_runtime_pooling_gives_each_row_its_unbatched_embedding(checkpoint: Path, pooling: str) -> None:
    # As the ModernBERT-base profile: no load-time pooling, pooling set at runtime.
    adapter = PyTorchEmbeddingAdapter(checkpoint, trust_remote_code=False, compute_precision="float32")
    adapter.load("cpu")
    options = {"pooling": pooling, "normalize": True}

    batched = adapter.encode([Item(text=SHORT), Item(text=LONG)], ["dense"], options=options).dense
    alone = [adapter.encode([Item(text=text)], ["dense"], options=options).dense for text in (SHORT, LONG)]

    assert batched is not None
    np.testing.assert_allclose(batched[0], alone[0][0], atol=1e-5)
    np.testing.assert_allclose(batched[1], alone[1][0], atol=1e-5)
