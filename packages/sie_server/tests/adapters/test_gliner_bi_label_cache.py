"""The GLiNER bi-encoder label-embedding cache must keep labels and embeddings aligned."""

from __future__ import annotations

from typing import Any

import pytest
from sie_server.adapters._prompt_limit import MAX_LABEL_CHARS
from sie_server.adapters.gliner_bi import GLiNERBiAdapter
from sie_server.types.inputs import InvalidInputError, Item

from .test_gliner_long_words import load
from .test_gliner_windows import PreprocessingGLiNER


class _FakeBiEncoder:
    def __init__(self) -> None:
        self.encoded: list[list[str]] = []
        self.predicted: list[tuple[list[str], list[str]]] = []

    def encode_labels(self, labels: list[str], batch_size: int = 8) -> list[str]:
        self.encoded.append(list(labels))
        return [f"embedding of {label}" for label in labels]

    def batch_predict_with_embeds(
        self, texts: list[str], embeds: list[str], labels: list[str], **_: Any
    ) -> list[list[dict[str, Any]]]:
        self.predicted.append((list(embeds), list(labels)))
        return [[] for _ in texts]


def test_reordered_labels_get_their_own_embeddings() -> None:
    adapter = GLiNERBiAdapter("test-model", precompute_labels=True)
    model = _FakeBiEncoder()
    adapter._model = model
    adapter._device = "cpu"

    for labels in (["person", "city"], ["city", "person"], ["person", "city"]):
        adapter.extract([Item(text="Ada lives in Paris")], labels=labels)

    for embeds, labels in model.predicted:
        assert embeds == [f"embedding of {label}" for label in labels]
    # The third request repeats the first label order and reuses its cached embeddings.
    assert model.encoded == [["person", "city"], ["city", "person"]]


class _NumberedLabels(PreprocessingGLiNER):
    """Records the labels as gliner numbers them, with the embeddings it matches to those numbers."""

    def __init__(self) -> None:
        super().__init__(bi_encoder=True)
        self.matched: list[tuple[dict[int, str], list[str]]] = []

    def encode_labels(self, labels: list[str], batch_size: int = 8) -> list[str]:
        return [f"embedding of {label}" for label in labels]

    def _process_batches(self, batches: Any, *args: Any, **kwargs: Any) -> list[list[Any]]:
        batches = list(batches)
        for batch in batches:
            numbered = batch["id_to_classes"]
            self.matched.append((numbered[0] if isinstance(numbered, list) else numbered, kwargs["labels_embeds"]))
        return super()._process_batches(batches, *args, **kwargs)


def test_a_repeated_label_does_not_shift_the_embeddings_of_the_labels_after_it() -> None:
    model = _NumberedLabels()
    adapter = load(GLiNERBiAdapter, model)

    adapter.extract([Item(text="Ada lives in Paris")], labels=["person", "person", "city", "animal"])

    ((numbered, embeddings),) = model.matched
    assert numbered == {1: "person", 2: "city", 3: "animal"}
    assert embeddings == ["embedding of person", "embedding of city", "embedding of animal"]


def test_bi_encoder_rejects_a_label_over_128_characters() -> None:
    adapter = GLiNERBiAdapter("test-model", precompute_labels=True)
    model = _FakeBiEncoder()
    adapter._model = model
    adapter._device = "cpu"
    item = Item(text="Ada lives in Paris")

    with pytest.raises(
        InvalidInputError, match=f"GLiNER bi-encoder labels may have at most {MAX_LABEL_CHARS} characters"
    ):
        adapter.extract([item], labels=["x" * (MAX_LABEL_CHARS + 1)])
    assert model.encoded == []
    assert model.predicted == []

    accepted = "y" * MAX_LABEL_CHARS
    output = adapter.extract([item], labels=[accepted])
    assert output.errors is None
    assert model.encoded == [[accepted]]
    assert model.predicted[0][1] == [accepted]
