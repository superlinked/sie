"""Profile-configured text recipe for PyTorchEmbeddingAdapter.

Prompts, pooling, normalization, Matryoshka widths, config overrides and the
float16 rule are profile options. google/embeddinggemma-2 is served with them.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from sie_server.adapters.pytorch_embedding.adapter import PyTorchEmbeddingAdapter
from sie_server.types.inputs import AudioInput, InvalidInputError, Item

QUERY_TEMPLATE = "task: search result | query: {text}"
DOCUMENT_TEMPLATE = "title: none | text: {text}"
REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"


class _FakeTokenizer:
    def __init__(self) -> None:
        self.texts: list[str] | None = None

    def __call__(self, texts: list[str], **kwargs: Any) -> Any:
        self.texts = list(texts)
        # One token per word, right-padded.
        lengths = [max(1, len(text.split())) for text in texts]
        width = max(lengths)
        mask = torch.tensor([[1] * n + [0] * (width - n) for n in lengths])
        encoded = MagicMock()
        encoded.to.return_value = {"input_ids": mask.clone(), "attention_mask": mask}
        return encoded


class _FakeModel:
    def __init__(self, hidden: torch.Tensor) -> None:
        self._hidden = hidden

    def __call__(self, **kwargs: Any) -> SimpleNamespace:
        batch, seq = kwargs["input_ids"].shape
        hidden = self._hidden[:, :1].expand(batch, seq, self._hidden.shape[-1]).clone()
        return SimpleNamespace(last_hidden_state=hidden)


def _adapter(hidden: torch.Tensor, **kwargs: Any) -> PyTorchEmbeddingAdapter:
    adapter = PyTorchEmbeddingAdapter("org/model", pooling="mean", **kwargs)
    adapter._device = "cpu"
    adapter._tokenizer = _FakeTokenizer()  # ty: ignore[invalid-assignment]
    adapter._model = _FakeModel(hidden)  # ty: ignore[invalid-assignment]
    adapter._dense_dim = int(hidden.shape[-1])
    return adapter


def _wide(width: int = 768) -> torch.Tensor:
    hidden = torch.zeros(1, 1, width)
    hidden[0, 0, 0] = 3.0
    hidden[0, 0, 1] = 4.0
    return hidden


class TestPrompts:
    def test_query_and_document_prompts_reach_the_tokenizer(self) -> None:
        adapter = _adapter(_wide(4), query_template=QUERY_TEMPLATE, doc_template=DOCUMENT_TEMPLATE)
        adapter.encode([Item(text="mars")], ["dense"], is_query=True)
        assert adapter._tokenizer.texts == ["task: search result | query: mars"]  # ty: ignore[unresolved-attribute]
        output = adapter.encode([Item(text="mars")], ["dense"], is_query=False)
        assert adapter._tokenizer.texts == ["title: none | text: mars"]  # ty: ignore[unresolved-attribute]
        assert output.dense is not None
        assert pytest.approx(output.dense[0, :2].tolist(), abs=1e-5) == [0.6, 0.8]

    def test_an_empty_template_disables_the_prompt(self) -> None:
        adapter = _adapter(_wide(4), query_template=QUERY_TEMPLATE)
        adapter.encode([Item(text="mars")], ["dense"], is_query=True, options={"query_template": ""})
        assert adapter._tokenizer.texts == ["mars"]  # ty: ignore[unresolved-attribute]


class TestMatryoshka:
    def test_truncate_dim_slices_then_renormalizes(self) -> None:
        adapter = _adapter(_wide(), matryoshka_dims=[128, 256, 512, 768])
        output = adapter.encode([Item(text="mars")], ["dense"], options={"truncate_dim": 128})
        assert output.dense is not None
        assert output.dense.shape == (1, 128)
        assert output.dense_dim == 128
        assert pytest.approx(output.dense[0, :2].tolist(), abs=1e-5) == [0.6, 0.8]

    @pytest.mark.parametrize(("truncate_dim", "width"), [(128, 128), (None, 768)])
    def test_the_model_encode_path_truncates_too(self, truncate_dim: int | None, width: int) -> None:
        adapter = _adapter(_wide(), matryoshka_dims=[128, 768], use_model_encode=True)
        model = MagicMock()
        model.encode.return_value = _wide()[:, 0]
        adapter._model = model  # ty: ignore[invalid-assignment]
        output = adapter.encode([Item(text="mars")], ["dense"], options={"truncate_dim": truncate_dim})
        assert output.dense is not None
        assert output.dense.shape == (1, width)
        assert output.dense_dim == width
        assert pytest.approx(output.dense[0, :2].tolist(), abs=1e-5) == [0.6, 0.8]

    def test_truncate_dim_slices_without_normalizing_when_normalize_is_off(self) -> None:
        adapter = _adapter(_wide(), matryoshka_dims=[128, 768], normalize=False)
        output = adapter.encode([Item(text="mars")], ["dense"], options={"truncate_dim": 128})
        assert output.dense is not None
        assert pytest.approx(output.dense[0, :2].tolist(), abs=1e-5) == [3.0, 4.0]

    def test_the_native_width_keeps_the_full_vector(self) -> None:
        adapter = _adapter(_wide(), matryoshka_dims=[128, 768])
        output = adapter.encode([Item(text="mars")], ["dense"], options={"truncate_dim": 768})
        assert output.dense is not None
        assert output.dense.shape == (1, 768)
        assert output.dense_dim == 768

    @pytest.mark.parametrize("value", [64, 384, 0, True, "256"])
    def test_untrained_widths_are_refused(self, value: object) -> None:
        adapter = _adapter(_wide(), matryoshka_dims=[128, 256, 512, 768])
        with pytest.raises(ValueError, match="truncate_dim"):
            adapter.encode([Item(text="mars")], ["dense"], options={"truncate_dim": value})

    def test_a_non_positive_width_is_refused_at_construction(self) -> None:
        with pytest.raises(ValueError, match="matryoshka_dims"):
            PyTorchEmbeddingAdapter("org/model", matryoshka_dims=[128, 0])


class TestTextOnly:
    @pytest.mark.parametrize(
        ("item", "modality"),
        [
            (Item(text="a cat", images=[{"data": b"not-an-image"}]), "image"),
            (Item(text="a clip", audio=AudioInput(data=b"abc", format="wav")), "audio"),
            (Item(text="a film", video={"data": b"mp4"}), "video"),
        ],
    )
    def test_items_carrying_media_are_refused_not_stripped(self, item: Item, modality: str) -> None:
        adapter = _adapter(_wide(4))
        with pytest.raises(InvalidInputError, match=modality):
            adapter.encode([item], ["dense"])

    def test_the_model_encode_path_refuses_media_too(self) -> None:
        adapter = _adapter(_wide(4), use_model_encode=True)
        adapter._model = MagicMock()  # ty: ignore[invalid-assignment]
        with pytest.raises(ValueError, match="image"):
            adapter.encode([Item(text="a cat", images=[{"data": b"not-an-image"}])], ["dense"])
        adapter._model.encode.assert_not_called()


def _load(adapter: PyTorchEmbeddingAdapter, device: str, model_config: Any, auto_config: Any = None) -> MagicMock:
    model = MagicMock()
    model.config = model_config
    model.to.return_value = model
    with (
        patch("sie_server.adapters.pytorch_embedding.adapter.AutoTokenizer"),
        patch("sie_server.adapters.pytorch_embedding.adapter.AutoModel") as auto_model,
        patch("sie_server.adapters.pytorch_embedding.adapter.AutoConfig") as auto_config_cls,
    ):
        auto_model.from_pretrained.return_value = model
        auto_config_cls.from_pretrained.return_value = auto_config
        adapter.load(device)
        return auto_model


class TestLoad:
    def test_config_overrides_are_applied_before_the_model_loads(self) -> None:
        config = SimpleNamespace(vision_config={"keep": True}, audio_config={"keep": True})
        adapter = PyTorchEmbeddingAdapter(
            "google/embeddinggemma-2",
            pooling="mean",
            revision=REVISION,
            trust_remote_code=False,
            config_overrides={"vision_config": None, "audio_config": None},
            dense_dim_field="text_config.embedding_dim",
            dense_dim=768,
        )
        model_config = SimpleNamespace(text_config=SimpleNamespace(embedding_dim=768))
        auto_model = _load(adapter, "cpu", model_config, auto_config=config)
        assert config.vision_config is None
        assert config.audio_config is None
        kwargs = auto_model.from_pretrained.call_args.kwargs
        assert kwargs["config"] is config
        assert kwargs["revision"] == REVISION
        assert kwargs["trust_remote_code"] is False
        assert adapter._dense_dim == 768

    def test_an_override_for_a_field_the_config_lacks_is_refused(self) -> None:
        adapter = PyTorchEmbeddingAdapter("org/model", config_overrides={"vison_config": None})
        with pytest.raises(ValueError, match="vison_config"):
            _load(adapter, "cpu", SimpleNamespace(hidden_size=8), auto_config=SimpleNamespace(vision_config=1))

    def test_without_overrides_the_checkpoint_config_is_not_reloaded(self) -> None:
        adapter = PyTorchEmbeddingAdapter("org/model", dense_dim=8)
        auto_model = _load(adapter, "cpu", SimpleNamespace(hidden_size=8))
        assert "config" not in auto_model.from_pretrained.call_args.kwargs

    def test_the_dimension_field_is_checked_against_the_catalog(self) -> None:
        adapter = PyTorchEmbeddingAdapter("org/model", dense_dim_field="text_config.embedding_dim", dense_dim=768)
        with pytest.raises(ValueError, match=r"text_config\.embedding_dim=512"):
            _load(adapter, "cpu", SimpleNamespace(text_config=SimpleNamespace(embedding_dim=512)))

    @pytest.mark.parametrize(
        ("device", "precision", "dtype"),
        [
            ("cuda:0", "float16", torch.bfloat16),
            ("cuda:0", "bfloat16", torch.bfloat16),
            ("cuda:0", "float32", torch.float32),
            ("mps", "float16", torch.float32),
            ("cpu", "bfloat16", torch.float32),
        ],
    )
    def test_float16_overflows_keeps_the_model_out_of_float16(
        self, device: str, precision: str, dtype: torch.dtype
    ) -> None:
        adapter = PyTorchEmbeddingAdapter("org/model", compute_precision=precision, float16_overflows=True, dense_dim=8)  # ty: ignore[invalid-argument-type]
        auto_model = _load(adapter, device, SimpleNamespace(hidden_size=8))
        assert auto_model.from_pretrained.call_args.kwargs["torch_dtype"] == dtype

    def test_float16_is_honoured_by_default(self) -> None:
        adapter = PyTorchEmbeddingAdapter("org/model", compute_precision="float16", dense_dim=8)
        auto_model = _load(adapter, "mps", SimpleNamespace(hidden_size=8))
        assert auto_model.from_pretrained.call_args.kwargs["torch_dtype"] == torch.float16
