"""Docling's PDF and image pipeline, without cuDNN autotuning."""

from __future__ import annotations

import logging
from contextvars import ContextVar

from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import ThreadedPdfPipelineOptions
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from torch import nn

from sie_server.adapters._conv_autotuning import skip_conv_autotuning

logger = logging.getLogger(__name__)

# The seconds that the next document may take, or None for the converter's option.
document_timeout_s: ContextVar[float | None] = ContextVar("document_timeout_s", default=None)


class NoAutotunePdfPipeline(StandardPdfPipeline):
    """``StandardPdfPipeline`` whose layout and table models skip cuDNN autotuning.

    Docling runs the stages of each document on new threads, and torch keeps
    the autotuner's results per thread, so every document would search again.
    """

    def __init__(self, pipeline_options: ThreadedPdfPipelineOptions) -> None:
        # A copy, because Docling finds a loaded pipeline by the values of the
        # converter's options, and execute() changes the time limit of this one.
        super().__init__(pipeline_options.model_copy())
        for stage, predictor in ((self.layout_model, "layout_predictor"), (self.table_model, "tf_predictor")):
            model = getattr(getattr(stage, predictor, None), "_model", None)
            if isinstance(model, nn.Module):
                skip_conv_autotuning(model)
            else:
                logger.warning(
                    "Docling's %s has no %s model; cuDNN autotunes its convolutions for each document",
                    type(stage).__name__,
                    predictor,
                )

    def execute(self, in_doc: InputDocument, raises_on_error: bool) -> ConversionResult:
        timeout_s = document_timeout_s.get()
        if timeout_s is not None:
            self.pipeline_options.document_timeout = timeout_s
        return super().execute(in_doc, raises_on_error)
