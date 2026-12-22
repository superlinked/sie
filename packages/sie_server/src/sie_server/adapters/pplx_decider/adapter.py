"""Text-only native Perplexity decisions through SIE extraction and decision APIs.

Format 1 checkpoints: every (state, question) is a complete chat-template row,
read out at its last token. Format 2 checkpoints (joint protocol v3): an item's
questions share one row and each is read out at its own marker; a row over the
window is bisected by questions, every chunk keeping the full state, exactly
as the reference does. Format 2 checkpoints with the chunked protocol (v4):
the context (system prompt and state, then the separator) is tokenized once
and every question chunk on its own; each question gets its own row, context
plus that chunk, read out at its final marker (the reference "separate" mode,
so answers never depend on the other questions). The checkpoint's
readout, temperature, pooling and attention mode are preserved. Rows never
truncate; oversized items fail independently before any of their rows run.
Actual input usage sums the complete, unpadded rows the backbone processed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import torch

from sie_server.adapters._checkpoint import resolve_checkpoint
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ERR_NOT_LOADED, ComputePrecision
from sie_server.adapters.decision.base import MAX_ITEM_TOKENS, DecisionBatchAdapter, Row, check_token_budget
from sie_server.adapters.errors import InputTooLongError
from sie_server.adapters.pplx_decider.model import DecisionModel, checkpoint_config, load_model, validate_tokenizer
from sie_server.adapters.pplx_decider.questions import (
    CONTEXT_END,
    SYSTEM_PROMPT,
    Question,
    chunked_context_messages,
    chunked_question_text,
    chunked_state_text,
    describe,
    joint_messages,
    messages,
    parse_questions,
)
from sie_server.types.inputs import InvalidInputError, Item

MAX_WINDOW = 8192
_CHECKPOINT_FILES = (
    "config.json",
    "decision_config.json",
    "joint_config.json",
    "readout.safetensors",
    "model*.safetensors",
    "model*.safetensors.index.json",
    "tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template*",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


class PerplexityDecisionAdapter(DecisionBatchAdapter):
    """Serve the checkpoint's native decision head, with no generation or remote code."""

    spec: ClassVar[AdapterSpec] = AdapterSpec(
        inputs=("text",),
        outputs=("json",),
        unload_fields=("_model", "_processor", "_tokenizer"),
        surfaces=("decisions",),
    )
    # The override below prices items from character counts alone.
    extract_item_costs_tokenizes = False

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        max_seq_length: int | None = None,
        max_forward_tokens: int = MAX_WINDOW,
        compute_precision: ComputePrecision = "bfloat16",
        revision: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Set serving bounds; optional architecture dependencies are loaded only in load()."""
        _ = kwargs
        if compute_precision not in {"bfloat16", "float32"}:
            raise ValueError("Perplexity decisions support bfloat16 or float32 compute precision")
        window = MAX_WINDOW if max_seq_length is None else max_seq_length
        if type(window) is not int or not 1 <= window <= MAX_WINDOW:
            raise ValueError("Perplexity max_seq_length must be between 1 and 8192")
        if type(max_forward_tokens) is not int or not window <= max_forward_tokens <= MAX_ITEM_TOKENS:
            raise ValueError("max_forward_tokens must cover one full row and be at most 32768")
        self._model_name_or_path = str(model_name_or_path)
        self._revision = revision
        self._compute_precision = compute_precision
        self._max_seq_length = window
        self._max_forward_tokens = max_forward_tokens
        self._model: DecisionModel | None = None
        self._processor: Any = None
        self._tokenizer: Any = None
        self._device: str | None = None
        self._codes: tuple[str, ...] = ()
        self._marker: str | None = None
        self._marker_id: int | None = None
        self._separator_id: int | None = None
        self._escapes: tuple[str, ...] = ()

    def load(self, device: str) -> None:
        """Load the locally resolved checkpoint with Transformers 5's native architecture."""
        from transformers import AutoProcessor

        directory = resolve_checkpoint(
            self._model_name_or_path, revision=self._revision, allow_patterns=_CHECKPOINT_FILES
        )
        config = checkpoint_config(directory)
        install_transformers_security_fixes()
        processor = AutoProcessor.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
        processor.tokenizer.padding_side = "left"
        validate_tokenizer(processor.tokenizer, config)
        dtype = self._resolve_dtype() if device.startswith("cuda") else torch.float32
        model = load_model(directory, config, device, dtype)
        self._model, self._processor = model, processor
        self._tokenizer, self._device = processor.tokenizer, device
        self._codes = tuple(config["codes"])
        specials = {str(token) for token in processor.tokenizer.all_special_tokens}
        if "joint" in config:
            marker = config["joint"]["marker"]
            self._marker = marker
            self._marker_id = processor.tokenizer.encode(marker, add_special_tokens=False)[0]
            specials.add(str(marker))
            separator = config["joint"].get("separator")
            if separator is not None:
                self._separator_id = processor.tokenizer.encode(separator, add_special_tokens=False)[0]
                specials.add(str(separator))
        self._escapes = tuple(sorted(specials, key=lambda token: (len(token), token), reverse=True))

    def _state(self, item: Item) -> str:
        return describe(self._raw_state(item), self._max_seq_length * 64)

    def _encode(self, chat: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        with self._tokenizer_guard():
            text = self._processor.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return dict(self._processor(text=[text], images=None, padding=True, truncation=False, return_tensors="pt"))

    def _joint_rows(self, index: int, state: str, questions: tuple[Question, ...]) -> list[Row]:
        """One row for all questions, bisected (reference order) only when it exceeds the window."""
        marker_id = self._marker_id
        if self._marker is None or marker_id is None:
            raise RuntimeError(ERR_NOT_LOADED)
        encoded = self._encode(joint_messages(state, questions, self._codes, self._marker, self._escapes))
        ids = self._checked(encoded)
        if ids.shape[1] > self._max_seq_length:
            if len(questions) == 1:
                raise InputTooLongError("A decision question with its state exceeds the window; no input was truncated")
            middle = len(questions) // 2
            return self._joint_rows(index, state, questions[:middle]) + self._joint_rows(
                index, state, questions[middle:]
            )
        markers = tuple(int(position) for position in ids[0].eq(marker_id).nonzero().flatten().tolist())
        if len(markers) != len(questions):
            raise ValueError("Readout markers do not match questions after tokenization")
        return [Row(index, questions, {name: tensor[0] for name, tensor in encoded.items()}, markers)]

    def _chunked_rows(self, index: int, state: str, questions: tuple[Question, ...]) -> list[Row]:
        """One row per question: the shared context and separator, then that question's chunk and marker."""
        marker_id, separator_id = self._marker_id, self._separator_id
        if marker_id is None or separator_id is None:
            raise RuntimeError(ERR_NOT_LOADED)
        with self._tokenizer_guard():
            text = self._processor.apply_chat_template(
                chunked_context_messages(state, self._escapes),
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            cut = text.rindex(CONTEXT_END)
            if not text[:cut].endswith(chunked_state_text(state, self._escapes)):
                raise ValueError("The chat template changed the decision state")
            context = dict(
                self._processor(text=[text[:cut]], images=None, padding=False, truncation=False, return_tensors="pt")
            )
            chunks = [
                [
                    *self._tokenizer.encode(
                        chunked_question_text(question, self._codes, self._escapes), add_special_tokens=False
                    ),
                    marker_id,
                ]
                for question in questions
            ]
        context_ids = self._checked(context)[0]
        context_ids = torch.cat([context_ids, context_ids.new_tensor([separator_id])])
        rows = []
        for question, chunk in zip(questions, chunks, strict=True):
            ids = torch.cat([context_ids, context_ids.new_tensor(chunk)])
            if ids.numel() > self._max_seq_length:
                raise InputTooLongError("A decision question with its state exceeds the window; no input was truncated")
            if int(ids.eq(marker_id).sum()) != 1 or int(ids[-1]) != marker_id:
                raise ValueError("Readout markers do not match questions after tokenization")
            inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
            for name in ("token_type_ids", "mm_token_type_ids"):
                if name in context:
                    inputs[name] = torch.zeros_like(ids, dtype=context[name].dtype)
            rows.append(Row(index, (question,), inputs, (ids.numel() - 1,)))
        return rows

    def _item_rows(self, index: int, item: Item, questions: tuple[Question, ...]) -> list[Row]:
        state = self._state(item)
        if self._separator_id is not None:
            return self._chunked_rows(index, state, questions)
        if self._marker is not None:
            return self._joint_rows(index, state, questions)
        rows = []
        tokens = 0
        # Prepare one row at a time: a request with many oversized questions
        # cannot materialize an unbounded, heavily padded tokenizer batch.
        for question in questions:
            encoded = self._encode(messages(state, question, self._codes, self._escapes))
            length = self._checked(encoded).shape[1]
            tokens = check_token_budget(length, tokens, self._max_seq_length)
            rows.append(Row(index, (question,), {name: tensor[0] for name, tensor in encoded.items()}))
        return rows

    def _forward(self, rows: list[Row]) -> list[list[float]]:
        """Probabilities per question, in row then question order."""
        model = self._model
        if model is None:
            raise RuntimeError(ERR_NOT_LOADED)
        longest = max(row.length for row in rows)
        inputs: dict[str, torch.Tensor] = {}
        for name in rows[0].inputs:
            pad = self._tokenizer.pad_token_id if name == "input_ids" else 0
            inputs[name] = torch.stack(
                [torch.nn.functional.pad(row.inputs[name], (longest - row.length, 0), value=pad) for row in rows]
            ).to(self._device)
        counts = [len(question.keys) for row in rows for question in row.questions]
        positions = None
        if any(row.markers is not None for row in rows):
            if not all(row.markers is not None for row in rows):
                raise ValueError("Joint and single-question rows cannot share a forward")
            row_index = [i for i, row in enumerate(rows) for _ in row.questions]
            col_index = [longest - row.length + m for row in rows for m in row.markers or ()]
            positions = (
                torch.tensor(row_index, device=self._device),
                torch.tensor(col_index, device=self._device),
            )
        with torch.inference_mode():
            probabilities = model(inputs, counts, positions).cpu().tolist()
        return [values[:count] for values, count in zip(probabilities, counts, strict=True)]

    def _check_decision_loaded(self) -> None:
        if self._model is None or self._processor is None:
            raise RuntimeError(ERR_NOT_LOADED)

    def extract_item_costs(
        self,
        items: list[Item],
        *,
        output_schema: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[int] | None:
        """Estimate complete prompt characters without tokenizing on the event loop."""
        _ = kwargs
        try:
            questions = parse_questions(output_schema)
        except (InvalidInputError, InputTooLongError):
            return None
        # Include the repeated state, question, system prompt, option codes and
        # estimated chat-template overhead. This only groups work: _item_rows
        # and extract still enforce the exact unpadded and padded token limits.
        prompt_chars = sum(
            len(SYSTEM_PROMPT)
            + len(question.instructions)
            + sum(map(len, question.descriptions))
            + 6 * len(question.keys)
            + 256
            for question in questions
        )
        limit = MAX_ITEM_TOKENS * 4
        costs: list[int] = []
        for item in items:
            try:
                costs.append(min(limit, len(questions) * len(self._state(item)) + prompt_chars))
            except (InvalidInputError, InputTooLongError):
                # Let extraction report the original per-item validation error.
                costs.append(limit)
        return costs
