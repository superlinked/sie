"""Reporting encode inputs that were cut to the model's input window.

Covers where the per-item flag is produced (the adapter hook and the encode
pipeline) and where the worker frames it onto the result (the queue executor
and the direct HTTP response builder).
"""

from __future__ import annotations

import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import msgpack
import msgpack_numpy
import numpy as np
import pytest
import torch
from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters.clip import CLIPAdapter
from sie_server.adapters.colbert import ColBERTAdapter
from sie_server.adapters.colbert_modernbert_flash.adapter import ColBERTModernBERTFlashAdapter
from sie_server.adapters.colbert_rotary_flash import ColBERTRotaryFlashAdapter
from sie_server.adapters.colpali import ColPaliAdapter
from sie_server.adapters.colqwen2 import ColQwen2Adapter
from sie_server.adapters.colqwen3 import ColQwen3Adapter
from sie_server.adapters.colsmol import ColSmolAdapter
from sie_server.adapters.pytorch_embedding.adapter import PyTorchEmbeddingAdapter
from sie_server.adapters.sentence_transformer import SentenceTransformerDenseAdapter
from sie_server.adapters.siglip.adapter import SiglipAdapter
from sie_server.adapters.topk_embed.adapter import TopkEmbedAdapter
from sie_server.api.encode import _build_response_items
from sie_server.core.encode_pipeline import EncodePipeline, _input_truncated_flags
from sie_server.core.inference_output import EncodeOutput
from sie_server.core.timing import RequestTiming
from sie_server.ipc_types import EncodeBatchItem, ProcessEncodeBatchRequest
from sie_server.queue_executor import QueueExecutor
from sie_server.types.inputs import Item
from tokenizers import Tokenizer
from tokenizers.models import WordLevel, WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

WINDOW = 8


_SPECIAL = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3}


def _word_tokenizer() -> PreTrainedTokenizerFast:
    """A real fast tokenizer: one id per word, wrapped in [CLS] ... [SEP]."""
    return _wrap(Tokenizer(WordLevel({**_SPECIAL, "w": 4}, unk_token="[UNK]")))  # noqa: S106 -- a vocabulary entry


def _cased_tokenizer() -> PreTrainedTokenizerFast:
    """One id for ``word``, four for ``WORD``: a cased vocabulary splits capitals."""
    vocab = {**_SPECIAL, "word": 4, "W": 5, "##O": 6, "##R": 7, "##D": 8}
    return _wrap(Tokenizer(WordPiece(vocab, unk_token="[UNK]")))  # noqa: S106 -- a vocabulary entry


def _wrap(backend: Tokenizer) -> PreTrainedTokenizerFast:
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",  # noqa: S106
        cls_token="[CLS]",  # noqa: S106
        sep_token="[SEP]",  # noqa: S106
        pad_token="[PAD]",  # noqa: S106
    )


def _words(count: int) -> str:
    return " ".join(["w"] * count)


class _TextEncoder(BaseAdapter):
    spec = AdapterSpec(inputs=("text",), outputs=("dense",), unload_fields=("_model",))

    def __init__(self, *, tokenizer: Any = None, max_seq_length: int | None = WINDOW) -> None:
        self._model = object()
        self._device = "cpu"
        self._tokenizer = tokenizer
        self._max_seq_length = max_seq_length

    def load(self, device: str) -> None:  # pragma: no cover - not exercised
        _ = device

    def encode(self, items: list[Item], output_types: list[str], **_: Any) -> EncodeOutput:
        return EncodeOutput(dense=np.zeros((len(items), 2), dtype=np.float32), batch_size=len(items))


class TestTextsExceedingWindow:
    def test_flags_only_texts_longer_than_the_window(self) -> None:
        adapter = _TextEncoder(tokenizer=_word_tokenizer())
        # Two special tokens per text: 6 words fit exactly in 8, 7 words do not.
        assert adapter.texts_exceeding_window([_words(1), _words(6), _words(7), _words(500)]) == [
            False,
            False,
            True,
            True,
        ]

    def test_does_not_change_the_shared_tokenizer(self) -> None:
        tokenizer = _word_tokenizer()
        adapter = _TextEncoder(tokenizer=tokenizer)
        adapter.texts_exceeding_window([_words(50)])
        # The check runs on a private copy; the adapter's own tokenizer keeps
        # producing untruncated output when asked for it.
        assert len(tokenizer(_words(50))["input_ids"]) == 52

    def test_unknown_without_a_window_or_tokenizer(self) -> None:
        assert _TextEncoder(tokenizer=_word_tokenizer(), max_seq_length=None).texts_exceeding_window(["w"]) is None
        assert _TextEncoder(tokenizer=None).texts_exceeding_window(["w"]) is None

    def test_unknown_when_the_tokenizer_fails(self) -> None:
        class _Broken:
            def __call__(self, *_: Any, **__: Any) -> Any:
                raise RuntimeError("tokenizer failure")

        assert _TextEncoder(tokenizer=_Broken()).texts_exceeding_window(["w"]) is None

    def test_short_texts_need_no_tokenizer(self) -> None:
        tokenizer = MagicMock(side_effect=AssertionError("must not tokenize"))
        adapter = _TextEncoder(tokenizer=tokenizer, max_seq_length=64)
        assert adapter.texts_exceeding_window(["short", "also short"]) == [False, False]

    def test_concurrent_first_callers_copy_the_tokenizer_once(self) -> None:
        adapter = _TextEncoder(tokenizer=_word_tokenizer())
        callers = 4
        ready = threading.Barrier(callers)

        def slow_copy(source: Any) -> Any:
            time.sleep(0.05)
            return copy.copy(source)

        def check(_: int) -> list[bool] | None:
            ready.wait(timeout=5)
            return adapter.texts_exceeding_window([_words(30)])

        with (
            patch("sie_server.adapters._base_adapter.copy.deepcopy", side_effect=slow_copy) as deepcopy,
            ThreadPoolExecutor(callers) as pool,
        ):
            assert list(pool.map(check, range(callers))) == [[True]] * callers
        deepcopy.assert_called_once()

    def test_a_failed_copy_is_not_retried_until_unload(self) -> None:
        adapter = _TextEncoder(tokenizer=_word_tokenizer())
        with patch("sie_server.adapters._base_adapter.copy.deepcopy", side_effect=TypeError("no copy")) as deepcopy:
            assert adapter.texts_exceeding_window([_words(30)]) is None
            assert adapter.texts_exceeding_window([_words(30)]) is None
        deepcopy.assert_called_once()
        adapter.unload()
        assert adapter.texts_exceeding_window([_words(30)]) == [True]

    def test_sentence_transformer_uses_the_library_window_and_tokenizer(self, tmp_path: Path) -> None:
        adapter = SentenceTransformerDenseAdapter(_tiny_sentence_transformer(tmp_path), max_seq_length=WINDOW)
        adapter.load("cpu")
        assert adapter.input_window() == WINDOW
        assert adapter.texts_exceeding_window([_words(6), _words(7)]) == [False, True]
        # Metering is untouched: the adapter still has no metering tokenizer.
        assert adapter.count_input_tokens([Item(text="w")]) is None
        # The library really cuts there: words past the window change nothing.
        fits, cut, longer = adapter.encode([Item(text=_words(n)) for n in (5, 7, 30)], ["dense"]).dense
        assert not np.allclose(fits, cut, atol=1e-4)
        np.testing.assert_allclose(cut, longer, atol=1e-5)

    def test_sentence_transformer_window_is_unknown_when_the_library_may_not_cut(self, tmp_path: Path) -> None:
        adapter = SentenceTransformerDenseAdapter(_tiny_sentence_transformer(tmp_path), max_seq_length=WINDOW)
        adapter.load("cpu")
        adapter._model[0].processing_kwargs = {"text": {"truncation": False}}
        assert adapter.input_window() is None
        # A checkpoint's own first module tokenizes with its own code.
        adapter._model = [SimpleNamespace(max_seq_length=WINDOW, tokenizer=_word_tokenizer())]
        assert adapter.input_window() is None


def _tiny_sentence_transformer(tmp_path: Path) -> str:
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.base.modules import Transformer
    from sentence_transformers.sentence_transformer.modules import Pooling
    from transformers import BertConfig, BertModel

    source = tmp_path / "bert"
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=5,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=64,
    )
    BertModel(config).save_pretrained(source)
    _word_tokenizer().save_pretrained(source)
    target = tmp_path / "model"
    SentenceTransformer(modules=[Transformer(str(source)), Pooling(8)], device="cpu").save(str(target))
    return str(target)


class TestAdapterWindows:
    """Each adapter reports the length its own tokenizer call cuts at, or none."""

    @pytest.mark.parametrize("adapter_class", [ColPaliAdapter, ColQwen2Adapter, ColSmolAdapter, ColQwen3Adapter])
    def test_none_when_the_processor_does_not_truncate(self, adapter_class: Any) -> None:
        adapter = adapter_class("unused")
        tokenizer = _word_tokenizer()
        tokenizer.model_max_length = WINDOW
        adapter._processor = SimpleNamespace(tokenizer=tokenizer)
        assert adapter.input_window() is None
        assert adapter.texts_exceeding_window([_words(500)]) is None
        # The metering cap is a different question and stays as it was.
        assert adapter._metering_max_length() == WINDOW

    def test_none_when_long_text_is_rejected(self) -> None:
        assert ColQwen3Adapter("unused", max_seq_length=WINDOW).input_window() is None

    def test_none_when_the_checkpoint_tokenizes(self) -> None:
        assert PyTorchEmbeddingAdapter("unused", max_seq_length=WINDOW, use_model_encode=True).input_window() is None
        assert PyTorchEmbeddingAdapter("unused", max_seq_length=WINDOW).input_window() == WINDOW

    def test_colbert_uses_the_longer_of_its_two_limits(self) -> None:
        # The check does not know whether an item is a query, so only the
        # larger limit can never flag a text that was read whole.
        assert ColBERTAdapter("unused", max_seq_length=64, query_max_length=8, doc_max_length=32).input_window() == 32
        assert ColBERTAdapter("unused", max_seq_length=64, query_max_length=8, doc_max_length=128).input_window() == 128
        for adapter_class in (ColBERTModernBERTFlashAdapter, ColBERTRotaryFlashAdapter):
            assert adapter_class("unused", max_seq_length=64, query_max_length=8).input_window() == 64
            assert adapter_class("unused", max_seq_length=64, query_max_length=128).input_window() == 128

    def test_topk_embed_ignores_the_whitespace_it_strips(self) -> None:
        adapter = TopkEmbedAdapter("unused")
        assert adapter.input_window() == max(adapter._query_max_length, adapter._doc_max_length)
        assert adapter._text_for_tokenizer("\n\n text \n") == "text"


def _registry(adapter: Any) -> MagicMock:
    registry = MagicMock()
    registry.get.return_value = adapter
    return registry


class TestPipelineFlags:
    @pytest.mark.asyncio
    async def test_counts_below_the_window_skip_the_tokenizer(self) -> None:
        adapter = _TextEncoder(tokenizer=_word_tokenizer())
        items = [Item(text=_words(2)), Item(text=_words(30)), Item(text=_words(6))]
        with patch.object(adapter, "texts_exceeding_window", wraps=adapter.texts_exceeding_window) as check:
            flags = await _input_truncated_flags(_registry(adapter), "m", items, [4, WINDOW, WINDOW])
        assert flags == [False, True, False]
        check.assert_called_once_with([_words(30), _words(6)])

    @pytest.mark.asyncio
    async def test_without_counts_every_text_is_checked(self) -> None:
        adapter = _TextEncoder(tokenizer=_word_tokenizer())
        items = [Item(text=_words(2)), Item(text=_words(30))]
        assert await _input_truncated_flags(_registry(adapter), "m", items, None) == [False, True]

    @pytest.mark.asyncio
    async def test_items_without_text_are_not_flagged(self) -> None:
        adapter = _TextEncoder(tokenizer=_word_tokenizer())
        items = [Item(text=""), Item(text=_words(30))]
        assert await _input_truncated_flags(_registry(adapter), "m", items, None) == [False, True]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("skipped", [None, "yes", [True], [1, 1]])
    async def test_only_a_well_formed_skip_record_leaves_items_out(self, skipped: Any) -> None:
        adapter = _TextEncoder(tokenizer=_word_tokenizer())
        items = [Item(text=_words(30)), Item(text=_words(30))]
        assert await _input_truncated_flags(_registry(adapter), "m", items, None, skipped) == [True, True]
        assert await _input_truncated_flags(_registry(adapter), "m", items, None, [True, False]) == [False, True]

    @pytest.mark.asyncio
    async def test_unknown_for_adapters_that_cannot_tell(self) -> None:
        items = [Item(text=_words(30))]
        assert await _input_truncated_flags(_registry(MagicMock()), "m", items, None) is None
        no_window = _TextEncoder(tokenizer=_word_tokenizer(), max_seq_length=None)
        assert await _input_truncated_flags(_registry(no_window), "m", items, None) is None
        missing = MagicMock()
        missing.get.side_effect = KeyError("m")
        assert await _input_truncated_flags(missing, "m", items, None) is None


class _Processor:
    """A CLIP or SigLIP processor over a real tokenizer, recording what it cut."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast) -> None:
        self.tokenizer = tokenizer

    def __call__(self, *, text: list[str], **kwargs: Any) -> Any:
        return self.tokenizer(text, **kwargs)


def _vision_adapter(adapter_class: Any, tokenizer: PreTrainedTokenizerFast, **kwargs: Any) -> Any:
    adapter = adapter_class("unused", **kwargs)
    adapter._processor = _Processor(tokenizer)
    adapter._model = SimpleNamespace(
        get_text_features=lambda input_ids, **_: torch.ones(input_ids.shape[0], 2),
        get_image_features=lambda pixel_values, **_: torch.ones(pixel_values.shape[0], 2),
    )
    adapter._preprocess_one = lambda *_, **__: torch.zeros(3, 2, 2)
    adapter._dense_dim = 2
    adapter._device = "cpu"
    return adapter


def _clip() -> CLIPAdapter:
    tokenizer = _word_tokenizer()
    tokenizer.model_max_length = WINDOW
    return _vision_adapter(CLIPAdapter, tokenizer)


def _siglip(tokenizer: PreTrainedTokenizerFast | None = None, **kwargs: Any) -> SiglipAdapter:
    return _vision_adapter(SiglipAdapter, tokenizer or _word_tokenizer(), max_seq_length=WINDOW, **kwargs)


async def _run_encode(adapter: BaseAdapter, items: list[Item]) -> RequestTiming:
    """Encode through the real pipeline, on its direct (unbatched) path."""
    registry = _registry(adapter)
    registry.preprocessor_registry.has_preprocessor.return_value = False
    registry.postprocessor_registry.transform_sync.return_value = 0.0
    config = MagicMock()
    config.inputs = None
    results, timing = await EncodePipeline.run_encode(
        registry=registry,
        model="m",
        items=items,
        output_types=["dense"],
        instruction=None,
        config=config,
        is_query=False,
        options={},
    )
    assert len(results) == len(items)
    return timing


_IMAGE = [{"data": b"unused"}]


class TestRunEncode:
    @pytest.mark.asyncio
    async def test_reports_the_items_that_were_cut(self) -> None:
        adapter = _TextEncoder(tokenizer=_word_tokenizer())
        timing = await _run_encode(adapter, [Item(text=_words(2)), Item(text=_words(30))])
        assert timing.input_truncated == [False, True]
        assert timing.input_token_counts == [4, WINDOW]

    @pytest.mark.asyncio
    async def test_siglip2_text_that_fits_once_lowercased_is_not_flagged(self) -> None:
        adapter = _siglip(_cased_tokenizer(), lowercase_text=True)
        # Lowercased: 2 words and 2 special tokens. As sent: 8 pieces and 2.
        timing = await _run_encode(adapter, [Item(text="WORD WORD"), Item(text=" ".join(["WORD"] * 7))])
        assert timing.input_truncated == [False, True]
        # A cased tower reads the same first text as more pieces and does cut it.
        assert (await _run_encode(_siglip(_cased_tokenizer()), [Item(text="WORD WORD")])).input_truncated == [True]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("make_adapter", [_clip, _siglip])
    async def test_a_caption_the_image_tower_never_read_is_not_flagged(self, make_adapter: Any) -> None:
        captioned = Item(text=_words(30), images=_IMAGE)
        assert (await _run_encode(make_adapter(), [captioned])).input_truncated == [False]
        mixed = await _run_encode(make_adapter(), [captioned, Item(text=_words(30))])
        assert mixed.input_truncated == [False, True]

    @pytest.mark.asyncio
    async def test_an_adapter_that_reads_text_and_images_still_flags_the_text(self) -> None:
        adapter = _TextEncoder(tokenizer=_word_tokenizer())
        timing = await _run_encode(adapter, [Item(text=_words(30), images=_IMAGE)])
        assert timing.input_truncated == [True]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("hook", ["input_window", "texts_exceeding_window", "_truncation_tokenizer"])
    async def test_a_hook_that_raises_does_not_fail_the_request(self, hook: str) -> None:
        adapter = _TextEncoder(tokenizer=_word_tokenizer())
        with patch.object(adapter, hook, side_effect=RuntimeError("broken override")):
            timing = await _run_encode(adapter, [Item(text=_words(30))])
        assert timing.input_truncated is None
        assert timing.input_token_counts == [WINDOW]


def _encode_request(texts: list[str]) -> ProcessEncodeBatchRequest:
    return ProcessEncodeBatchRequest(
        model_id="test/model",
        items=[
            EncodeBatchItem(
                work_item_id=f"req-1.{i}",
                request_id="req-1",
                item_index=i,
                total_items=len(texts),
                timestamp=time.time(),
                item={"id": f"item-{i}", "text": text},
                output_types=["dense"],
            )
            for i, text in enumerate(texts)
        ],
    )


def _queue_registry(adapter: BaseAdapter) -> MagicMock:
    registry = MagicMock()
    registry.device = "cpu"
    config = MagicMock()
    config.sie_id = "test/model"
    config.outputs = ["dense"]
    config.tasks.encode.dense.dim = 2
    config.resolve_profile.return_value.runtime = {}
    registry.get_config.return_value = config
    registry.get.return_value = adapter
    return registry


def _unpack(result: bytes) -> dict[str, Any]:
    return msgpack.unpackb(result, object_hook=msgpack_numpy.decode, raw=False)


class TestQueueFraming:
    @pytest.mark.asyncio
    async def test_only_truncated_items_carry_the_flag(self) -> None:
        executor = QueueExecutor(_queue_registry(_TextEncoder()))

        async def fake_run_encode(**kwargs: Any) -> tuple[list[dict[str, Any]], RequestTiming]:
            timing = RequestTiming()
            timing.input_token_counts = [3, WINDOW]
            timing.input_truncated = [False, True]
            dense = np.array([0.6, 0.8], dtype=np.float32)
            return [{"dense": dense.copy()} for _ in kwargs["items"]], timing

        with patch.object(EncodePipeline, "run_encode", new=AsyncMock(side_effect=fake_run_encode)):
            outcome = await executor.process_encode_batch(_encode_request(["short", "long"]))

        fits, cut = outcome.outcomes
        assert fits.disposition == cut.disposition == "publish_and_ack"
        if fits.result_msgpack:
            assert "truncated" not in _unpack(fits.result_msgpack)
        else:
            assert fits.raw_output is not None
        assert cut.raw_output is None
        cut_item = _unpack(cut.result_msgpack)
        assert cut_item["truncated"] is True
        assert cut_item["id"] == "item-1"
        assert list(cut_item["dense"]["values"]) == pytest.approx([0.6, 0.8])
        assert cut.units is not None
        assert cut.units.input_tokens == WINDOW

    @pytest.mark.asyncio
    async def test_unknown_truncation_frames_items_exactly_as_before(self) -> None:
        executor = QueueExecutor(_queue_registry(_TextEncoder()))

        async def fake_run_encode(**kwargs: Any) -> tuple[list[dict[str, Any]], RequestTiming]:
            dense = np.array([0.6, 0.8], dtype=np.float32)
            return [{"dense": dense.copy()} for _ in kwargs["items"]], RequestTiming()

        with patch.object(EncodePipeline, "run_encode", new=AsyncMock(side_effect=fake_run_encode)):
            outcome = await executor.process_encode_batch(_encode_request(["long"]))

        (only,) = outcome.outcomes
        if only.result_msgpack:
            assert "truncated" not in _unpack(only.result_msgpack)


class TestHttpResponseItems:
    def test_flag_only_on_truncated_items(self) -> None:
        config = MagicMock()
        config.tasks.encode.dense.dim = 2
        items = [Item(id="a", text="short"), Item(id="b", text="long")]
        results = [{"dense": np.zeros(2, dtype=np.float32)} for _ in items]
        built = _build_response_items(items, results, config, [False, True])
        assert "truncated" not in built[0]
        assert built[1]["truncated"] is True
        assert all("truncated" not in item for item in _build_response_items(items, results, config, None))
