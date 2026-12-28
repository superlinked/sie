"""Docling's layout and table models run without cuDNN autotuning and leave the process setting alone."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F
from docling.datamodel.base_models import InputFormat
from docling_ibm_models.tableformer.models.table04_rs.tablemodel04_rs import TableModel04_rs
from safetensors.torch import save_model
from sie_server.adapters._conv_autotuning import _NO_AUTOTUNE
from sie_server.adapters.docling.adapter import _TINY_PDF_BYTES, DoclingAdapter
from sie_server.adapters.docling.pipeline import NoAutotunePdfPipeline
from sie_server.types.inputs import Item
from torch.nn.modules.conv import _ConvNd
from transformers import RTDetrImageProcessor, RTDetrResNetConfig, RTDetrV2Config, RTDetrV2ForObjectDetection

_TABLE_CONFIG: dict[str, Any] = {
    "dataset_wordmap": {
        "word_map_tag": {
            tag: index
            for index, tag in enumerate(
                [
                    "<pad>",
                    "<unk>",
                    "<start>",
                    "<end>",
                    "ecel",
                    "fcel",
                    "lcel",
                    "ucel",
                    "xcel",
                    "nl",
                    "ched",
                    "rhed",
                    "srow",
                ]
            )
        },
        "word_map_cell": {"<pad>": 0},
    },
    "model": {
        "type": "TableModel04_rs",
        "enc_image_size": 4,
        "hidden_dim": 512,
        "tag_attention_dim": 8,
        "tag_embed_dim": 8,
        "tag_decoder_dim": 512,
        "bbox_attention_dim": 8,
        "bbox_embed_dim": 8,
        "bbox_classes": 2,
        "enc_layers": 1,
        "dec_layers": 1,
        "nheads": 2,
        "dropout": 0.0,
    },
    "train": {"bbox": True},
    "predict": {"max_steps": 4, "pdf_cell_iou_thres": 0.05},
}


@pytest.fixture(autouse=True)
def _restore_torch_settings() -> Iterator[None]:
    benchmark, threads = torch.backends.cudnn.benchmark, torch.get_num_threads()
    yield
    torch.backends.cudnn.benchmark = benchmark
    torch.set_num_threads(threads)  # Docling's predictors set it on the CPU


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An artifact root as Docling reads it, with small models of random weights."""
    root = tmp_path_factory.mktemp("docling-artifacts")
    layout = root / "docling-project--docling-layout-heron"
    backbone = RTDetrResNetConfig(
        embedding_size=8,
        hidden_sizes=[8, 8, 8, 8],
        depths=[1, 1, 1, 1],
        layer_type="basic",
        out_features=["stage2", "stage3", "stage4"],
    )
    config = RTDetrV2Config(
        backbone_config=backbone,
        encoder_in_channels=[8, 8, 8],
        encoder_hidden_dim=16,
        encoder_ffn_dim=16,
        encoder_attention_heads=2,
        d_model=16,
        decoder_in_channels=[16, 16, 16],
        decoder_ffn_dim=16,
        decoder_attention_heads=2,
        decoder_layers=1,
        num_queries=4,
        num_labels=17,
    )
    RTDetrV2ForObjectDetection(config).save_pretrained(layout)
    RTDetrImageProcessor(size={"height": 64, "width": 64}).save_pretrained(layout)

    tables = root / "docling-project--docling-models" / "model_artifacts" / "tableformer" / "accurate"
    tables.mkdir(parents=True)
    (tables / "tm_config.json").write_text(json.dumps(_TABLE_CONFIG), encoding="utf-8")
    table_config = _TABLE_CONFIG | {"model": _TABLE_CONFIG["model"] | {"save_dir": str(tables)}}
    table_model = TableModel04_rs(table_config, {"word_map": _TABLE_CONFIG["dataset_wordmap"]}, "cpu")
    save_model(table_model, str(tables / "tableformer_accurate.safetensors"))
    return root


@pytest.fixture
def adapter(artifacts: Path) -> DoclingAdapter:
    adapter = DoclingAdapter()
    adapter._loaded = True
    adapter._device = "cpu"
    adapter._artifacts_path = artifacts
    return adapter


@pytest.fixture
def autotuned(monkeypatch: pytest.MonkeyPatch) -> list[torch.Size]:
    """Record the input shape of every ``F.conv2d`` call, which reads the process-wide setting."""
    shapes: list[torch.Size] = []
    real = F.conv2d

    def recording(input: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        shapes.append(input.shape)
        return real(input, *args, **kwargs)

    monkeypatch.setattr(F, "conv2d", recording)
    return shapes


@pytest.fixture
def benchmark_arguments(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record the ``benchmark`` argument of every convolution that sets it for its own call."""
    arguments: list[bool] = []
    real = torch._convolution

    def recording(*args: Any) -> torch.Tensor:
        arguments.append(args[9])
        return real(*args)

    monkeypatch.setattr(torch, "_convolution", recording)
    return arguments


def _pipeline(adapter: DoclingAdapter, input_format: InputFormat) -> NoAutotunePdfPipeline:
    converter = adapter._get_converter(ocr_enabled=False)
    converter.initialize_pipeline(input_format)
    (pipeline,) = converter.initialized_pipelines.values()
    return pipeline


def test_a_document_is_parsed_without_autotuning(
    adapter: DoclingAdapter, autotuned: list[torch.Size], benchmark_arguments: list[bool]
) -> None:
    torch.backends.cudnn.benchmark = True
    output = adapter.extract([Item(document={"data": _TINY_PDF_BYTES, "format": "pdf"})])
    assert output.errors is None
    assert output.pages == [1]
    assert benchmark_arguments
    assert not any(benchmark_arguments)
    assert autotuned == []
    assert torch.backends.cudnn.benchmark is True


@pytest.mark.parametrize("input_format", [InputFormat.PDF, InputFormat.IMAGE])
def test_no_docling_model_keeps_an_autotuned_convolution(adapter: DoclingAdapter, input_format: InputFormat) -> None:
    pipeline = _pipeline(adapter, input_format)
    for model in (pipeline.layout_model.layout_predictor._model, pipeline.table_model.tf_predictor._model):
        convolutions = [module for module in model.modules() if isinstance(module, _ConvNd)]
        assert convolutions
        assert not [module for module in convolutions if type(module) not in _NO_AUTOTUNE.values()]


def test_the_table_model_runs_without_autotuning(
    adapter: DoclingAdapter, autotuned: list[torch.Size], benchmark_arguments: list[bool]
) -> None:
    torch.backends.cudnn.benchmark = True
    model = _pipeline(adapter, InputFormat.PDF).table_model.tf_predictor._model
    with torch.inference_mode():
        model.predict(torch.rand(1, 3, 64, 64), max_steps=2, k=1)
    assert benchmark_arguments
    assert not any(benchmark_arguments)
    assert autotuned == []


def test_a_stage_without_its_predictor_is_reported(
    adapter: DoclingAdapter, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    layout = MagicMock(create_instance=lambda **_: object())
    monkeypatch.setattr("docling.pipeline.standard_pdf_pipeline.get_layout_factory", lambda **_: layout)
    with caplog.at_level(logging.WARNING, logger="sie_server.adapters.docling.pipeline"):
        _pipeline(adapter, InputFormat.PDF)
    assert [record.args for record in caplog.records] == [("object", "layout_predictor")]
