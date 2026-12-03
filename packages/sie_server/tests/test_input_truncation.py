"""Reporting encode inputs that were cut to the model's input window.

Covers where the per-item flag is produced (the adapter hook and the encode
pipeline) and where the worker frames it onto the result (the queue executor
and the direct HTTP response builder).
"""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import msgpack
import msgpack_numpy
import numpy as np
import pytest
from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters.sentence_transformer import SentenceTransformerDenseAdapter
from sie_server.api.encode import _build_response_items
from sie_server.core.encode_pipeline import EncodePipeline, _input_truncated_flags
from sie_server.core.inference_output import EncodeOutput
from sie_server.core.timing import RequestTiming
from sie_server.ipc_types import EncodeBatchItem, ProcessEncodeBatchRequest
from sie_server.queue_executor import QueueExecutor
from sie_server.types.inputs import Item
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

WINDOW = 8


def _word_tokenizer() -> PreTrainedTokenizerFast:
    """A real fast tokenizer: one id per word, wrapped in [CLS] ... [SEP]."""
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3, "w": 4}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))  # noqa: S106 -- a vocabulary entry, not a secret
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

    def test_sentence_transformer_uses_the_library_window_and_tokenizer(self) -> None:
        adapter = SentenceTransformerDenseAdapter("unused")
        model = MagicMock()
        model.tokenizer = _word_tokenizer()
        model.max_seq_length = WINDOW
        adapter._model = model
        assert adapter.input_window() == WINDOW
        assert adapter.texts_exceeding_window([_words(6), _words(7)]) == [False, True]
        # Metering is untouched: the adapter still has no metering tokenizer.
        assert adapter.count_input_tokens([Item(text="w")]) is None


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
    async def test_unknown_for_adapters_that_cannot_tell(self) -> None:
        items = [Item(text=_words(30))]
        assert await _input_truncated_flags(_registry(MagicMock()), "m", items, None) is None
        no_window = _TextEncoder(tokenizer=_word_tokenizer(), max_seq_length=None)
        assert await _input_truncated_flags(_registry(no_window), "m", items, None) is None
        missing = MagicMock()
        missing.get.side_effect = KeyError("m")
        assert await _input_truncated_flags(missing, "m", items, None) is None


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
