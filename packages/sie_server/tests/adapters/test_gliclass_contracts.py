import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from gliclass import GLiClassModel
from sie_server.adapters import gliclass as gliclass_adapter
from sie_server.adapters.errors import InputTooLongError
from sie_server.adapters.gliclass import GLiClassAdapter
from sie_server.core.load_errors import LoadErrorClass, classify_load_error
from sie_server.types.inputs import Item
from tokenizers import Tokenizer, models, pre_tokenizers


class _CountingTokenizer:
    """One token per word, plus CLS/SEP when special tokens are added."""

    truncation_side = "right"

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 2

    def __call__(
        self,
        texts: list[str],
        *,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, list[list[int]]]:
        extra = 2 if add_special_tokens else 0
        counts = [len(text.split()) + extra for text in texts]
        if truncation:
            assert max_length is not None
            counts = [min(count, max_length) for count in counts]
        return {"input_ids": [list(range(count)) for count in counts]}


class _Pipe:
    """A gliclass pipe whose model returns fixed logits per text."""

    max_length = 512

    def __init__(self, logits: dict[str, list[float]]) -> None:
        self.logits = logits
        self.texts: list[str] = []
        self.model = self._model

    def prepare_inputs(self, texts: list[str], labels: list[str], same_labels: bool = False, **_: Any) -> dict:
        self.texts = list(texts)
        return {"input_ids": torch.ones(len(texts), 4, dtype=torch.long)}

    def _resolve_max_num_classes(self, labels: list[str], same_labels: bool) -> int:
        return len(labels)

    def _model(self, **_: Any) -> SimpleNamespace:
        return SimpleNamespace(logits=torch.tensor([self.logits[text] for text in self.texts]))


def _adapter(logits: dict[str, list[float]]) -> GLiClassAdapter:
    adapter = GLiClassAdapter("test-model", max_seq_length=512)
    adapter._attach(_Pipe(logits), _CountingTokenizer())  # ty:ignore[invalid-argument-type]
    return adapter


def test_exact_document_token_counts_align_with_classification_batch() -> None:
    adapter = _adapter({"two words": [1.0, 0.0], "three whole words": [0.0, 1.0]})

    output = adapter.extract(
        [Item(text="two words"), Item(text="three whole words")],
        labels=["positive", "negative"],
    )

    assert output.input_token_counts == [4, 5]
    assert output.classifications is not None
    assert [row[0]["label"] for row in output.classifications] == ["positive", "negative"]


@pytest.mark.parametrize("threshold", [True, "0.5", None, -0.1, 1.1, float("nan"), float("inf"), 10**1000])
def test_threshold_rejects_non_finite_and_non_numeric_values(threshold: object) -> None:
    adapter = _adapter({"hello": [1.0, 0.0]})

    with pytest.raises(ValueError, match="finite number between 0 and 1"):
        adapter.extract(
            [Item(text="hello")],
            labels=["positive", "negative"],
            options={"threshold": threshold},
        )


@pytest.mark.parametrize("labels", [[""], ["positive", "positive"], ["   "]])
def test_labels_must_be_non_empty_and_unique(labels: list[str]) -> None:
    adapter = _adapter({"hello": [1.0, 0.0]})

    with pytest.raises(ValueError, match="labels"):
        adapter.extract([Item(text="hello")], labels=labels)


@pytest.mark.parametrize("score", [True, "0.8", -0.1, 1.1, float("nan"), float("inf"), 10**1000])
def test_scores_must_be_finite_probabilities(score: object) -> None:
    with pytest.raises(ValueError, match="invalid classification score"):
        GLiClassAdapter._validate_score(score)


@pytest.mark.parametrize("classification_type", ["single-label", "multi-label"])
def test_non_finite_model_logits_are_refused(classification_type: str) -> None:
    adapter = _adapter({"hello": [math.nan, 0.0]})

    with pytest.raises(ValueError, match="invalid classification score"):
        adapter.extract(
            [Item(text="hello")],
            labels=["positive", "negative"],
            options={"classification_type": classification_type},
        )


def test_fewer_class_slots_than_labels_is_an_overflow() -> None:
    adapter = _adapter({"hello": [1.0]})
    pipe = adapter._pipe
    assert isinstance(pipe, _Pipe)
    pipe._resolve_max_num_classes = lambda labels, same_labels: 1  # ty:ignore[invalid-assignment]

    with pytest.raises(InputTooLongError):
        adapter.extract([Item(text="hello")], labels=["positive", "negative"])


def _tokenizer_checkpoint(path: Path, **config: object) -> Path:
    """Tokenizer files of a checkpoint: a word-level vocabulary and ``config`` as tokenizer_config.json."""
    words = ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "<<LABEL>>", "<<SEP>>", "positive", "good"]
    backend = Tokenizer(models.WordLevel({word: index for index, word in enumerate(words)}, unk_token="[UNK]"))  # noqa: S106
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.save(str(path / "tokenizer.json"))
    special = {"unk_token": "[UNK]", "pad_token": "[PAD]", "cls_token": "[CLS]", "sep_token": "[SEP]"}
    (path / "tokenizer_config.json").write_text(json.dumps({**special, **config}), encoding="utf-8")
    return path


class TestTokenizerLoading:
    def test_transformers5_tokenizer_class_falls_back_to_fast_tokenizer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import transformers

        calls: list[tuple[str, dict[str, object]]] = []

        def auto(name: str, **kwargs: object) -> object:
            raise ValueError("Tokenizer class TokenizersBackend does not exist or is not currently imported.")

        def fast(name: str, **kwargs: object) -> str:
            calls.append((name, kwargs))
            return "fast-tokenizer"

        monkeypatch.setattr(gliclass_adapter, "get_tokenizer_config", lambda name, **kwargs: {})
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", auto)
        monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained", fast)
        adapter = GLiClassAdapter("org/model", revision="abc123")

        assert adapter._load_tokenizer({"revision": "abc123"}) == "fast-tokenizer"
        assert calls == [("org/model", {"revision": "abc123"})]

    def test_other_tokenizer_errors_propagate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import transformers

        def auto(name: str, **kwargs: object) -> object:
            raise ValueError("Unrecognized model identifier")

        monkeypatch.setattr(gliclass_adapter, "get_tokenizer_config", lambda name, **kwargs: {})
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", auto)

        with pytest.raises(ValueError, match="Unrecognized model identifier"):
            GLiClassAdapter("org/model")._load_tokenizer({})

    @pytest.mark.parametrize("tokenizer_class", ["DebertaV2Tokenizer", "TokenizersBackend"])
    @pytest.mark.parametrize(
        "extra", [["<<LABEL>>", "<<SEP>>"], {"label_token": "<<LABEL>>", "sep_token_2": "<<SEP>>"}]
    )
    def test_extra_special_tokens_load_as_a_list_or_a_mapping(
        self, tmp_path: Path, tokenizer_class: str, extra: list[str] | dict[str, str]
    ) -> None:
        checkpoint = _tokenizer_checkpoint(tmp_path, tokenizer_class=tokenizer_class, extra_special_tokens=extra)

        tokenizer = GLiClassAdapter(str(checkpoint))._load_tokenizer({})

        assert {"<<LABEL>>", "<<SEP>>"} <= set(tokenizer.all_special_tokens)
        ids = tokenizer("<<LABEL>>positive<<SEP>>good")["input_ids"]
        assert tokenizer.convert_ids_to_tokens(ids)[:4] == ["<<LABEL>>", "positive", "<<SEP>>", "good"]

    def test_a_missing_tokenizer_config_keeps_its_own_error(self, tmp_path: Path) -> None:
        with pytest.raises((OSError, ValueError)):
            GLiClassAdapter(str(tmp_path))._load_tokenizer({})


class TestCalibrationHead:
    """The bundled gliclass library ignores a checkpoint's calibration head."""

    @pytest.fixture
    def loaded(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """Names of the weights a load reads; the config comes from the checkpoint directory."""
        names: list[str] = []

        def weights(name: str, **_: object) -> object:
            names.append(name)
            raise RuntimeError("weights were read")

        monkeypatch.setattr(GLiClassModel, "from_pretrained", weights)
        return names

    @staticmethod
    def _checkpoint(path: Path, **overrides: object) -> str:
        config = {
            "model_type": "GLiClass",
            "architecture_type": "uni-encoder",
            "encoder_config": {"model_type": "deberta-v2", "hidden_size": 8, "num_hidden_layers": 1},
            **overrides,
        }
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return str(path)

    @pytest.mark.parametrize("encoder", ["deberta-v2", "unknown-to-this-transformers"])
    def test_a_checkpoint_with_a_calibration_head_is_refused_before_its_weights_load(
        self, tmp_path: Path, loaded: list[str], encoder: str
    ) -> None:
        checkpoint = self._checkpoint(tmp_path, use_calibrator=True, encoder_config={"model_type": encoder})

        with pytest.raises(ValueError, match="use_calibrator") as refused:
            GLiClassAdapter(checkpoint).load("cpu")

        assert loaded == []
        assert checkpoint in str(refused.value)
        assert classify_load_error(refused.value).error_class is LoadErrorClass.CONFIG

    @pytest.mark.parametrize("overrides", [{}, {"use_calibrator": False}])
    def test_a_checkpoint_without_one_loads(
        self, tmp_path: Path, loaded: list[str], overrides: dict[str, object]
    ) -> None:
        checkpoint = self._checkpoint(tmp_path, **overrides)

        with pytest.raises(RuntimeError, match="weights were read"):
            GLiClassAdapter(checkpoint).load("cpu")

        assert loaded == [checkpoint]


class TestModernBertRopeCompatibility:
    """Checkpoints saved with transformers 5 keep ModernBERT RoPE bases in rope_parameters."""

    @staticmethod
    def _config(**overrides: object) -> object:
        from transformers import ModernBertConfig

        fields: dict[str, object] = {"num_hidden_layers": 4, "global_attn_every_n_layers": 3}
        fields.update(overrides)
        return ModernBertConfig(**fields)

    def test_rope_parameters_fill_the_transformers4_fields(self) -> None:
        from sie_server.adapters.gliclass import _restore_modernbert_rope_fields

        config = self._config(
            rope_parameters={
                "full_attention": {"rope_theta": 160000.0, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 160000.0, "rope_type": "default"},
            },
            layer_types=["full_attention", "sliding_attention", "sliding_attention", "full_attention"],
        )
        assert config.local_rope_theta == 10000.0  # the transformers 4 default a v5 checkpoint would get

        assert _restore_modernbert_rope_fields(config) is True
        assert config.local_rope_theta == 160000.0
        assert config.global_rope_theta == 160000.0

    def test_transformers4_checkpoints_are_left_alone(self) -> None:
        from sie_server.adapters.gliclass import _restore_modernbert_rope_fields

        config = self._config(local_rope_theta=10000.0, global_rope_theta=160000.0)

        assert _restore_modernbert_rope_fields(config) is False
        assert config.local_rope_theta == 10000.0

    def test_non_modernbert_encoders_are_left_alone(self) -> None:
        from sie_server.adapters.gliclass import _restore_modernbert_rope_fields
        from transformers import DebertaV2Config

        assert _restore_modernbert_rope_fields(DebertaV2Config()) is False

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"rope_parameters": {"sliding_attention": {"rope_theta": 1.0, "rope_type": "yarn"}}}, "not supported"),
            ({"rope_parameters": {"rope_theta": 1.0, "rope_type": "default"}}, "keys"),
            (
                {
                    "rope_parameters": {"full_attention": {"rope_theta": 1.0}},
                    "layer_types": ["full_attention", "full_attention", "sliding_attention", "full_attention"],
                },
                "layer_types",
            ),
        ],
    )
    def test_layouts_transformers4_cannot_express_are_rejected(self, overrides: dict[str, object], match: str) -> None:
        from sie_server.adapters.gliclass import _restore_modernbert_rope_fields

        with pytest.raises(ValueError, match=match):
            _restore_modernbert_rope_fields(self._config(**overrides))
