from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer, SparseEncoder
from sentence_transformers.base.modality import InputFormatter
from sentence_transformers.base.modules import Router, Transformer
from sentence_transformers.sparse_encoder.modules import SparseStaticEmbedding
from sie_server.adapters._sentence_transformer_input import read_strings_as_text, text_input, text_pairs
from sie_server.adapters.cross_encoder import CrossEncoderAdapter
from sie_server.adapters.sentence_transformer import SentenceTransformerDenseAdapter, SentenceTransformerSparseAdapter
from sie_server.adapters.st_sparse_vision.adapter import SparseEncoderVisionAdapter
from sie_server.types.inputs import Item

NAMED = {"text": "hello"}


def _transformer(*modalities: str, message_format: str = "structured") -> Any:
    return Mock(spec=Transformer, modalities=list(modalities), input_formatter=Mock(message_format=message_format))


def _router(**routes: Any) -> Any:
    router = Mock(spec=Router, sub_modules={name: [module] for name, module in routes.items()})
    router.modalities = sorted({kind for module in routes.values() for kind in module.modalities})
    router._resolve_route.side_effect = lambda task, modality: task if task in routes else "document"
    return router


def _model(model_class: Any, module: Any) -> Any:
    model = MagicMock(spec=model_class, modalities=module.modalities, prompts={})
    model.__getitem__.return_value = module
    return model


STATIC = Mock(spec=SparseStaticEmbedding, modalities=["text"])
MIXED = _router(query=STATIC, document=_transformer("text", "image"))
SPLIT = _router(document=_transformer("text"), image=_transformer("image"))


@pytest.mark.parametrize(
    ("module", "task", "expected"),
    [
        (_transformer("text"), None, "hello"),
        (_transformer("text", "message"), None, "hello"),
        (_transformer("text", "image"), None, NAMED),
        (STATIC, "query", "hello"),
        (MIXED, "query", "hello"),
        (MIXED, "document", NAMED),
        (MIXED, None, NAMED),
        (SPLIT, None, NAMED),
    ],
)
def test_the_named_form_is_used_where_the_module_takes_it(module: Any, task: str | None, expected: Any) -> None:
    assert text_input(_model(SparseEncoder, module), "hello", task=task) == expected


@pytest.mark.parametrize(
    ("module", "named"),
    [
        (_transformer("text"), False),
        (_transformer("text", "image"), False),
        (_transformer("text", "message", message_format="flat"), False),
        (_transformer("text", "message"), True),
    ],
)
def test_a_pair_is_named_only_for_messages_with_typed_parts(module: Any, named: bool) -> None:
    pairs = [("hello", "world")]
    expected = [({"text": "hello"}, {"text": "world"})] if named else pairs
    assert text_pairs(_model(CrossEncoder, module), pairs) == expected


def test_a_named_pair_renders_as_the_same_messages() -> None:
    formatter = InputFormatter(model_type="any", message_format="structured", supported_modalities=["text"])
    assert formatter.pair_to_messages(({"text": "hello"}, {"text": "world"})) == formatter.pair_to_messages(
        ("hello", "world")
    )


def test_every_transformer_of_a_loaded_model_reads_strings_as_text() -> None:
    transformers = [_transformer("text", "image"), _transformer("image")]
    read_strings_as_text(Mock(modules=lambda: iter([Mock(), *transformers])))
    assert [module.input_formatter.supported_modalities for module in transformers] == [["text"], ["text"]]


@pytest.mark.parametrize("is_query", [True, False])
@pytest.mark.parametrize("adapter_class", [SparseEncoderVisionAdapter, SentenceTransformerSparseAdapter])
def test_the_sparse_adapters_use_the_named_form(adapter_class: Any, is_query: bool) -> None:
    model = _model(SparseEncoder, _transformer("text", "image"))
    encode = model.encode_query if is_query else model.encode_document
    encode.return_value = torch.sparse_coo_tensor(torch.tensor([[0], [1]]), torch.tensor([0.5]), size=(1, 4))
    adapter = adapter_class("model")
    adapter._model, adapter._device = model, "cpu"
    adapter.encode([Item(text="hello")], ["sparse"], is_query=is_query)
    assert encode.call_args.args[0] == [NAMED]


def test_the_dense_adapter_uses_the_named_form() -> None:
    model = _model(SentenceTransformer, _transformer("text", "image"))
    model.encode.return_value = np.zeros((1, 4), dtype=np.float32)
    adapter = SentenceTransformerDenseAdapter("model")
    adapter._model, adapter._device, adapter._dense_dim = model, "cpu", 4
    adapter.encode([Item(text="hello")], ["dense"])
    assert model.encode.call_args.args[0] == [NAMED]


def test_the_reranker_uses_the_named_form() -> None:
    model = _model(CrossEncoder, _transformer("text", "image", "message"))
    model.predict.return_value = np.zeros(1, dtype=np.float32)
    adapter = CrossEncoderAdapter("model")
    adapter._model, adapter._device = model, "cpu"
    adapter.score(Item(text="hello"), [Item(text="world")])
    adapter.score_pairs([Item(text="hello")], [Item(text="world")])
    assert [call.args[0] for call in model.predict.call_args_list] == [[({"text": "hello"}, {"text": "world"})]] * 2
