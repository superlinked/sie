from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import transformers
from sie_server.adapters._cuda_graphs import RECORDING_LOCK
from sie_server.adapters.whisper.adapter import WhisperAdapter
from sie_server.core.prepared import AudioPayload, PreparedItem
from sie_server.core.preprocessor.audio import AudioPreprocessor
from sie_server.types.inputs import AudioInput, Item


def _payload(*, duration_ms: int = 1_000) -> AudioPayload:
    sample_count = duration_ms * 16
    return AudioPayload(
        pcm_s16le=b"\x00\x00" * sample_count,
        sample_rate=16_000,
        sample_count=sample_count,
        duration_ms=duration_ms,
        source_sample_rate=44_100,
        source_sample_count=duration_ms * 44 + duration_ms // 10,
        source_channels=2,
        container="wav",
    )


def _loaded_adapter(output: Any) -> tuple[WhisperAdapter, MagicMock]:
    pipeline = MagicMock(return_value=output)
    processor = MagicMock()
    processor.get_prompt_ids.return_value = torch.tensor([1, 2], dtype=torch.long)
    processor.feature_extractor.n_samples = 480_000
    adapter = WhisperAdapter("openai/whisper-large-v3-turbo", pipeline_batch_size=4)
    adapter._model = MagicMock()
    adapter._processor = processor
    adapter._pipeline = pipeline
    adapter._preprocessor = AudioPreprocessor()
    adapter._device = "cpu"
    return adapter, pipeline


def test_capabilities_and_encode_contract() -> None:
    adapter = WhisperAdapter("openai/whisper-large-v3-turbo")

    assert adapter.capabilities.inputs == ["audio"]
    assert adapter.capabilities.outputs == ["json"]
    assert adapter.dims.dense is None
    with pytest.raises(NotImplementedError, match=r"Use extract\(\) instead"):
        adapter.encode([Item(text="hello")], ["dense"])


def test_extract_requires_loaded_prepared_audio() -> None:
    adapter = WhisperAdapter("openai/whisper-large-v3-turbo")
    with pytest.raises(RuntimeError, match="Model not loaded"):
        adapter.extract([Item()])

    adapter, _ = _loaded_adapter({"text": "hello", "chunks": []})
    with pytest.raises(ValueError, match="Rust-prepared audio"):
        adapter.extract([Item()])
    with pytest.raises(TypeError, match="non-audio prepared item"):
        adapter.extract(
            [Item(audio=AudioInput(data=b"wav"))],
            prepared_items=[SimpleNamespace(payload=object())],
        )


def test_extract_batches_pcm_and_maps_word_and_segment_timestamps() -> None:
    adapter, pipeline = _loaded_adapter(
        {
            "text": " Hello world.",
            "chunks": [
                {"text": " Hello", "timestamp": (0.0, 0.4), "language": "english"},
                {"text": " world.", "timestamp": (0.4, 0.9), "language": "english"},
            ],
        }
    )
    payload = _payload()

    output = adapter.extract(
        [Item()],
        instruction="domain vocabulary",
        options={
            "language": "en",
            "temperature": 0.0,
            "timestamp_granularities": ["word", "segment"],
        },
        prepared_items=[PreparedItem(payload=payload, cost=1, original_index=0)],
    )

    assert output.batch_size == 1
    assert output.entities == [[]]
    assert output.data == [
        {
            "text": " Hello world.",
            "language": "english",
            "duration_ms": 1_000,
            "words": [
                {"word": " Hello", "start": 0.0, "end": 0.4},
                {"word": " world.", "start": 0.4, "end": 0.9},
            ],
            "segments": [
                {"id": 0, "start": 0.0, "end": 0.9, "text": " Hello world."},
            ],
        }
    ]
    inputs = pipeline.call_args.args[0]
    assert len(inputs) == 1
    assert inputs[0]["sampling_rate"] == 16_000
    assert inputs[0]["raw"].dtype == np.float32
    assert np.count_nonzero(inputs[0]["raw"]) == 0
    call_kwargs = pipeline.call_args.kwargs
    prompt_ids = call_kwargs["generate_kwargs"].pop("prompt_ids")
    assert isinstance(prompt_ids, torch.Tensor)
    assert prompt_ids.device == torch.device("cpu")
    assert torch.equal(prompt_ids, torch.tensor([1, 2]))
    assert call_kwargs == {
        "batch_size": 4,
        "return_timestamps": "word",
        "return_language": True,
        "generate_kwargs": {
            "language": "en",
            "temperature": 0.0,
        },
    }


@pytest.mark.parametrize(
    ("options", "held"), [({"temperature": 0.4}, True), ({"temperature": 0.0}, False), ({}, False)]
)
def test_only_sampling_holds_graph_recordings_off(options: dict[str, Any], held: bool) -> None:
    adapter, pipeline = _loaded_adapter({"text": "hello", "chunks": []})
    seen: list[bool] = []
    output = pipeline.return_value
    pipeline.side_effect = lambda *args, **kwargs: seen.append(RECORDING_LOCK.locked()) or output

    adapter.extract(
        [Item()], options=options, prepared_items=[PreparedItem(payload=_payload(), cost=1, original_index=0)]
    )

    assert seen == [held]
    assert not RECORDING_LOCK.locked()


def test_extract_moves_prompt_ids_to_inference_device() -> None:
    adapter, pipeline = _loaded_adapter({"text": "hello", "chunks": []})
    adapter._device = "meta"

    adapter.extract(
        [Item()],
        instruction="domain vocabulary",
        prepared_items=[PreparedItem(payload=_payload(), cost=1, original_index=0)],
    )

    prompt_ids = pipeline.call_args.kwargs["generate_kwargs"]["prompt_ids"]
    assert isinstance(prompt_ids, torch.Tensor)
    assert prompt_ids.device == torch.device("meta")


def test_extract_separates_short_and_long_audio_pipeline_batches() -> None:
    adapter, pipeline = _loaded_adapter(
        [
            {"text": "short", "chunks": []},
            {"text": "long", "chunks": []},
        ]
    )
    short = _payload(duration_ms=1_000)
    long = _payload(duration_ms=30_001)
    pipeline.side_effect = [
        [{"text": "short", "chunks": []}],
        [{"text": "long", "chunks": []}],
    ]

    output = adapter.extract(
        [Item(), Item()],
        prepared_items=[
            PreparedItem(payload=short, cost=short.duration_ms, original_index=0),
            PreparedItem(payload=long, cost=long.duration_ms, original_index=1),
        ],
    )

    assert [result["text"] for result in output.data] == ["short", "long"]
    assert pipeline.call_count == 2
    assert len(pipeline.call_args_list[0].args[0][0]["raw"]) == short.sample_count
    assert len(pipeline.call_args_list[1].args[0][0]["raw"]) == long.sample_count
    assert pipeline.call_args_list[0].kwargs["return_timestamps"] is False
    assert pipeline.call_args_list[1].kwargs["return_timestamps"] is True


def test_extract_runs_long_audio_one_recording_per_pipeline_batch() -> None:
    adapter, pipeline = _loaded_adapter(None)
    short_payloads = [_payload(duration_ms=1_000), _payload(duration_ms=2_000)]
    long_payloads = [_payload(duration_ms=31_000), _payload(duration_ms=45_000)]
    pipeline.side_effect = [
        [{"text": "short-1", "chunks": []}, {"text": "short-2", "chunks": []}],
        [{"text": "long-1", "chunks": []}, {"text": "long-2", "chunks": []}],
    ]
    payloads = [short_payloads[0], long_payloads[0], short_payloads[1], long_payloads[1]]

    output = adapter.extract(
        [Item() for _ in payloads],
        prepared_items=[
            PreparedItem(payload=payload, cost=payload.duration_ms, original_index=index)
            for index, payload in enumerate(payloads)
        ],
    )

    assert [result["text"] for result in output.data] == ["short-1", "long-1", "short-2", "long-2"]
    short_call, long_call = pipeline.call_args_list
    assert [len(item["raw"]) for item in short_call.args[0]] == [p.sample_count for p in short_payloads]
    assert short_call.kwargs["batch_size"] == 4
    assert [len(item["raw"]) for item in long_call.args[0]] == [p.sample_count for p in long_payloads]
    assert long_call.kwargs["batch_size"] == 1


def test_extract_requests_segment_timestamps_for_short_audio() -> None:
    adapter, pipeline = _loaded_adapter(
        {
            "text": "hello",
            "chunks": [{"text": "hello", "timestamp": (0.0, 0.9), "language": "english"}],
        }
    )

    output = adapter.extract(
        [Item()],
        options={"timestamp_granularities": ["segment"]},
        prepared_items=[PreparedItem(payload=_payload(), cost=1, original_index=0)],
    )

    assert pipeline.call_args.kwargs["return_timestamps"] is True
    assert output.data[0]["segments"] == [{"id": 0, "start": 0.0, "end": 0.9, "text": "hello"}]


def _switch_to_eager_like_whisper_generate(
    adapter: WhisperAdapter,
    seen: list[str],
    *,
    error: Exception | None = None,
) -> Any:
    """Pipeline stand-in that changes the config the way Whisper's generate() does for token timestamps."""

    def run(inputs: list[dict[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
        config = adapter._model.config
        seen.append(config._attn_implementation)
        if kwargs["return_timestamps"] == "word":
            config._attn_implementation = "eager"
        if error is not None:
            raise error
        return [{"text": "hello", "chunks": []} for _ in inputs]

    return run


def test_extract_restores_attention_after_word_timestamps() -> None:
    adapter, pipeline = _loaded_adapter(None)
    adapter._model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
    seen: list[str] = []
    pipeline.side_effect = _switch_to_eager_like_whisper_generate(adapter, seen)
    short, long = _payload(duration_ms=1_000), _payload(duration_ms=31_000)
    prepared = [
        PreparedItem(payload=short, cost=short.duration_ms, original_index=0),
        PreparedItem(payload=long, cost=long.duration_ms, original_index=1),
    ]

    adapter.extract([Item(), Item()], options={"timestamp_granularities": ["word"]}, prepared_items=prepared)
    assert adapter._model.config._attn_implementation == "sdpa"
    adapter.extract([Item(), Item()], prepared_items=prepared)

    # Each word-timestamp call starts on sdpa, and so do the plain calls after them.
    assert seen == ["sdpa", "sdpa", "sdpa", "sdpa"]
    assert adapter._model.config._attn_implementation == "sdpa"


def test_extract_restores_attention_when_word_timestamps_fail() -> None:
    adapter, pipeline = _loaded_adapter(None)
    adapter._model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
    pipeline.side_effect = _switch_to_eager_like_whisper_generate(adapter, [], error=RuntimeError("decode failed"))

    with pytest.raises(RuntimeError, match="decode failed"):
        adapter.extract(
            [Item()],
            options={"timestamp_granularities": ["word"]},
            prepared_items=[PreparedItem(payload=_payload(), cost=1, original_index=0)],
        )

    assert adapter._model.config._attn_implementation == "sdpa"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"unknown": True}, "unsupported Whisper options"),
        ({"language": ""}, "language must be"),
        ({"temperature": True}, "temperature must be"),
        ({"temperature": 1.1}, "temperature must be"),
        ({"timestamp_granularities": "word"}, "must be a list"),
        ({"timestamp_granularities": ["token"]}, "unsupported timestamp"),
    ],
)
def test_extract_rejects_invalid_options(options: dict[str, Any], message: str) -> None:
    adapter, _ = _loaded_adapter({"text": "hello", "chunks": []})

    with pytest.raises(ValueError, match=message):
        adapter.extract(
            [Item()],
            options=options,
            prepared_items=[PreparedItem(payload=_payload(), cost=1, original_index=0)],
        )


def test_extract_rejects_labels_schema_and_misaligned_pipeline() -> None:
    prepared = [PreparedItem(payload=_payload(), cost=1, original_index=0)]
    adapter, _ = _loaded_adapter([])

    with pytest.raises(ValueError, match="entity labels"):
        adapter.extract([Item()], labels=["person"], prepared_items=prepared)
    with pytest.raises(ValueError, match="output_schema"):
        adapter.extract([Item()], output_schema={"type": "object"}, prepared_items=prepared)
    with pytest.raises(RuntimeError, match="misaligned batch"):
        adapter.extract([Item()], prepared_items=prepared)


def test_direct_preprocessor_uses_rust_and_strips_encoded_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    decode_audio = MagicMock(
        return_value={
            "pcm_s16le": b"\x00\x00" * 17,
            "sample_rate": 16_000,
            "sample_count": 17,
            "duration_ms": 2,
            "source_sample_rate": 44_100,
            "source_sample_count": 45,
            "source_channels": 2,
            "container": "wav",
        }
    )
    rust_extension = SimpleNamespace(decode_audio=decode_audio)
    monkeypatch.setattr(
        "sie_server.core.preprocessor.audio.importlib.import_module",
        lambda name: rust_extension,
    )
    item = Item(audio={"data": b"encoded", "format": "wav", "sample_rate": 44_100})

    batch = AudioPreprocessor().prepare([item], config=MagicMock())

    decode_audio.assert_called_once_with(b"encoded", "wav")
    assert item.audio == {"data": b"encoded", "format": "wav", "sample_rate": 44_100}
    assert batch.modality == "audio"
    assert batch.total_cost == 2
    assert batch.items[0].payload.duration_ms == 2


def _decode_to_sample_counts(monkeypatch: pytest.MonkeyPatch, sample_counts: list[int]) -> None:
    """Make the Rust decoder return one 16 kHz recording per sample count, in order."""
    decoded = iter(sample_counts)

    def decode_audio(data: bytes, fmt: str | None) -> dict[str, Any]:
        sample_count = next(decoded)
        return {
            "pcm_s16le": b"",
            "sample_rate": 16_000,
            "sample_count": sample_count,
            "duration_ms": sample_count // 16,
            "source_sample_rate": 16_000,
            "source_sample_count": sample_count,
            "source_channels": 1,
            "container": "wav",
        }

    monkeypatch.setattr(
        "sie_server.core.preprocessor.audio.importlib.import_module",
        lambda name: SimpleNamespace(decode_audio=decode_audio),
    )


def test_direct_preprocessor_flags_audio_past_the_threshold_to_run_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    items = [Item(audio={"data": b"encoded", "format": "wav"}) for _ in range(2)]

    _decode_to_sample_counts(monkeypatch, [480_000, 480_001])
    flagged = AudioPreprocessor(runs_alone_above_samples=480_000).prepare(items, config=MagicMock())
    _decode_to_sample_counts(monkeypatch, [480_000, 480_001])
    default = AudioPreprocessor().prepare(items, config=MagicMock())

    assert [item.runs_alone for item in flagged.items] == [False, True]
    assert [item.runs_alone for item in default.items] == [False, False]
    # Cost stays the duration either way.
    assert [item.cost for item in flagged.items] == [30_000, 30_000]


def test_load_flags_audio_past_one_feature_window_to_run_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    processor = MagicMock()
    processor.feature_extractor.n_samples = 160_000
    adapter = WhisperAdapter("openai/whisper-large-v3-turbo")
    # Resolve the lazy attributes first, or the patches below can miss the
    # `from transformers import ...` inside load() and reach the Hub.
    for name in ("AutoProcessor", "AutoModelForSpeechSeq2Seq", "pipeline"):
        getattr(transformers, name)

    with (
        patch("transformers.AutoProcessor") as auto_processor,
        patch("transformers.AutoModelForSpeechSeq2Seq") as auto_model,
        patch("transformers.pipeline") as pipeline,
    ):
        auto_processor.from_pretrained.return_value = processor
        adapter.load("cpu")

    auto_processor.from_pretrained.assert_called_once()
    auto_model.from_pretrained.assert_called_once()
    pipeline.assert_called_once()
    preprocessor = adapter.get_preprocessor()
    assert preprocessor is not None
    _decode_to_sample_counts(monkeypatch, [160_000, 160_001])
    batch = preprocessor.prepare(
        [Item(audio={"data": b"encoded", "format": "wav"}) for _ in range(2)],
        config=MagicMock(),
    )
    assert [item.runs_alone for item in batch.items] == [False, True]


def _tiny_whisper() -> transformers.WhisperForConditionalGeneration:
    config = transformers.WhisperConfig(
        vocab_size=200,
        num_mel_bins=16,
        encoder_layers=3,
        decoder_layers=2,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        d_model=32,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=50,
        max_target_positions=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=199,
        decoder_start_token_id=1,
        suppress_tokens=None,
        begin_suppress_tokens=None,
        attn_implementation="sdpa",
    )
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(config).eval()
    model.generation_config.alignment_heads = [[0, 1], [1, 2]]
    model.generation_config.no_timestamps_token_id = 100
    model.generation_config.is_multilingual = False
    model.generation_config.max_new_tokens = 12
    return model


def test_word_timestamps_do_not_keep_the_encoders_attention_weights() -> None:
    model = _tiny_whisper()
    kept: list[int] = []
    postprocess = model._postprocess_outputs

    def record(seek_outputs: Any, *args: Any, **kwargs: Any) -> Any:
        kept.append(len(seek_outputs.get("encoder_attentions") or ()))
        return postprocess(seek_outputs, *args, **kwargs)

    model._postprocess_outputs = record
    features = torch.randn(2, 16, 100)

    def transcribe() -> dict[str, torch.Tensor]:
        model.config._attn_implementation = "sdpa"
        return model.generate(
            features,
            attention_mask=torch.ones(2, 100, dtype=torch.long),
            return_token_timestamps=True,
            return_timestamps=False,
        )

    expected = transcribe()
    assert kept == [3]

    adapter = WhisperAdapter("openai/whisper-large-v3-turbo")
    for name in ("AutoProcessor", "AutoModelForSpeechSeq2Seq", "pipeline"):
        getattr(transformers, name)
    with (
        patch("transformers.AutoProcessor"),
        patch("transformers.AutoModelForSpeechSeq2Seq") as auto_model,
        patch("transformers.pipeline"),
    ):
        auto_model.from_pretrained.return_value = model
        adapter.load("cpu")
    kept.clear()
    actual = transcribe()

    assert kept == [0]
    assert actual.keys() == expected.keys()
    assert all(torch.equal(actual[key], expected[key]) for key in expected)


def test_direct_preprocessor_reports_missing_audio_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_extension(name: str) -> None:
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(
        "sie_server.core.preprocessor.audio.importlib.import_module",
        missing_extension,
    )

    with pytest.raises(RuntimeError, match="SIE image or workspace build"):
        AudioPreprocessor().prepare(
            [Item(audio={"data": b"encoded", "format": "wav"})],
            config=MagicMock(),
        )


def test_direct_preprocessor_rejects_declared_sample_rate_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rust_extension = SimpleNamespace(
        decode_audio=lambda data, fmt: {
            "pcm_s16le": b"\x00\x00" * 16,
            "sample_rate": 16_000,
            "sample_count": 16,
            "duration_ms": 1,
            "source_sample_rate": 48_000,
            "source_channels": 1,
            "source_sample_count": 48,
            "container": "wav",
        }
    )
    monkeypatch.setattr(
        "sie_server.core.preprocessor.audio.importlib.import_module",
        lambda name: rust_extension,
    )

    with pytest.raises(ValueError, match="does not match decoded"):
        AudioPreprocessor().prepare(
            [Item(audio={"data": b"encoded", "sample_rate": 44_100})],
            config=MagicMock(),
        )
