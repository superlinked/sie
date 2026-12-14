"""Fixed-head text classifiers: Hugging Face ``AutoModelForSequenceClassification`` checkpoints.

The classes are the checkpoint's ``config.id2label``, so a request sends no
labels. Scores follow transformers' ``TextClassificationPipeline``: a softmax
over every class for a single-label head, an independent sigmoid per class for a
``multi_label_classification`` head or a head with one class. Regression heads
are refused at load.

``labels`` selects a subset of the classes to return, without renormalizing,
and every class is returned best first. ``options.overflow_policy`` ``error``
fails an item longer than the window with ``INPUT_TOO_LONG``. Otherwise the
first ``max_seq_length`` tokens are read.

The questions of a fixed-question decision model are its classes. An
``output_schema`` mapping of predicate questions, each selecting a class by
``name``, is answered with that class's score. The profile's load-time
``labels`` maps each class name to its index, a copy of the checkpoint's
``config.id2label`` that the decision routes read without loading the model;
the load fails when the two disagree.
"""

from __future__ import annotations

import logging
import reprlib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from sie_server.adapters._flash_base import FlashBaseAdapter
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ERR_NOT_LOADED, ComputePrecision
from sie_server.adapters.decision.label_scoring import input_error_answer, refuses_segment
from sie_server.core.extract_cost import MAX_EXTRACT_LABELS
from sie_server.core.inference_output import ExtractItemError, ExtractOutput
from sie_server.types.inputs import InvalidInputError
from sie_server.types.overflow_policy import DEFAULT_OVERFLOW_POLICY, VALID_OVERFLOW_POLICIES
from sie_server.types.responses import Classification, ErrorCode

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from sie_server.types.inputs import Item

logger = logging.getLogger(__name__)

_OPTIONS = frozenset({"overflow_policy"})
_OFFSET_POSITION_MODEL_TYPES = frozenset(
    {"roberta", "xlm-roberta", "xlm-roberta-xl", "camembert", "roberta-prelayernorm", "data2vec-text"}
)
_NO_LIMIT = 1 << 40
_MAX_QUOTED_CHARS = 64
_MAX_LISTED_LABELS = 32
# Bounds a value's repr while it is built, whatever its size or nesting.
_REPR = reprlib.Repr(maxstring=_MAX_QUOTED_CHARS, maxother=_MAX_QUOTED_CHARS, maxlong=_MAX_QUOTED_CHARS)


class SequenceClassificationAdapter(FlashBaseAdapter):
    """Serve a fine-tuned classification head through ``extract``."""

    spec: ClassVar[AdapterSpec] = AdapterSpec(
        inputs=("text",),
        outputs=("json",),
        unload_fields=("_model", "_tokenizer", "_dtype"),
        surfaces=("decisions", "fixed_questions"),
    )

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        max_seq_length: int | None = None,
        max_forward_tokens: int = 16384,
        compute_precision: ComputePrecision = "float16",
        attn_implementation: str | None = None,
        revision: str | None = None,
        labels: Mapping[str, int] | None = None,
        **kwargs: Any,
    ) -> None:
        """``max_seq_length`` counts special tokens and is clamped to the checkpoint's limits.

        ``max_forward_tokens`` is the padded-token budget of one forward pass.
        CPU always runs float32, and probabilities are computed in float32.
        ``labels`` maps every class name to its index in ``config.id2label``.
        """
        _ = kwargs
        if max_seq_length is not None and (
            isinstance(max_seq_length, bool) or not isinstance(max_seq_length, int) or max_seq_length < 2
        ):
            raise ValueError("max_seq_length must be an integer of at least 2")
        if isinstance(max_forward_tokens, bool) or not isinstance(max_forward_tokens, int) or max_forward_tokens < 1:
            raise ValueError("max_forward_tokens must be a positive integer")
        if labels is not None and isinstance(labels, Mapping) and any(not isinstance(name, str) for name in labels):
            raise ValueError(
                "labels must name each class with a string. Quote a name such as yes, no, on or off, "
                "which YAML reads as a boolean"
            )
        if labels is not None and (
            not isinstance(labels, Mapping)
            or not labels
            or any(not name for name in labels)
            or any(isinstance(index, bool) or not isinstance(index, int) for index in labels.values())
        ):
            raise ValueError("labels must map class names to their integer indices in config.id2label")
        self._configured_labels = None if labels is None else dict(labels)
        self._model_name_or_path = str(model_name_or_path)
        self._max_seq_length = max_seq_length
        self._max_forward_tokens = max_forward_tokens
        self._compute_precision = compute_precision
        self._attn_implementation = attn_implementation
        self._revision = revision

        self._model: Any = None
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._device: str | None = None
        self._dtype: torch.dtype | None = None
        self._labels: tuple[str, ...] = ()
        self._label_index: dict[str, int] = {}
        self._sigmoid = False
        self._max_length = 0
        self._pad_token_id = 0

    def _resolve_dtype(self) -> torch.dtype:
        if self._device is None or not self._device.startswith(("cuda", "mps")):
            return torch.float32
        return super()._resolve_dtype()

    def load(self, device: str) -> None:
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        install_transformers_security_fixes()
        self._device = device
        self._dtype = self._resolve_dtype()
        shared: dict[str, Any] = {}
        if self._revision is not None:
            shared["revision"] = self._revision

        config = AutoConfig.from_pretrained(self._model_name_or_path, **shared)
        labels, sigmoid = self._read_head(config)
        if self._configured_labels is not None and self._configured_labels != {
            name: index for index, name in enumerate(labels)
        }:
            listed = ", ".join(f"{_quoted(name)}: {index}" for index, name in enumerate(labels[:_MAX_LISTED_LABELS]))
            more = f" and {len(labels) - _MAX_LISTED_LABELS} more" if len(labels) > _MAX_LISTED_LABELS else ""
            raise ValueError(
                f"labels must map every class of the checkpoint's config.id2label to its index ({listed}{more})"
            )
        if hasattr(config, "reference_compile"):
            # ModernBERT otherwise torch.compiles its embeddings on the first CUDA call.
            config.reference_compile = False

        model_kwargs: dict[str, Any] = {"config": config, "dtype": self._dtype}
        if self._attn_implementation is not None:
            model_kwargs["attn_implementation"] = self._attn_implementation
        tokenizer = AutoTokenizer.from_pretrained(self._model_name_or_path, **shared)
        model = AutoModelForSequenceClassification.from_pretrained(self._model_name_or_path, **shared, **model_kwargs)
        model.to(device)
        model.eval()

        capacity = self._capacity(tokenizer, config)
        if self._max_seq_length is not None:
            max_length = min(self._resolve_tokenizer_ceiling(tokenizer, model, self._max_seq_length), capacity)
        elif capacity < _NO_LIMIT:
            max_length = capacity
        else:
            raise ValueError("Set max_seq_length: the checkpoint declares no sequence length limit")
        if max_length <= tokenizer.num_special_tokens_to_add(pair=False):
            raise ValueError("max_seq_length leaves no room for text next to the special tokens")
        if max_length > self._max_forward_tokens:
            raise ValueError(f"max_forward_tokens must be at least the {max_length}-token window")
        configured = getattr(model.config, "pad_token_id", None)
        pad = configured if tokenizer.pad_token_id is None else tokenizer.pad_token_id
        if pad is None:
            raise ValueError("Neither the tokenizer nor config.pad_token_id defines a padding token")
        if configured is not None and configured != pad:
            raise ValueError(f"The tokenizer pads with id {pad} but config.pad_token_id is {configured}")
        # Last-token heads (GPT-2 style) find each row's end through config.pad_token_id.
        model.config.pad_token_id = pad

        self._tokenizer = tokenizer
        self._model = model
        self._labels = labels
        self._label_index = {label: index for index, label in enumerate(labels)}
        self._sigmoid = sigmoid
        self._max_length = max_length
        self._pad_token_id = int(pad)
        logger.info(
            "Loaded %s: %d classes, max_length=%d, dtype=%s",
            self._model_name_or_path,
            len(labels),
            max_length,
            self._dtype,
        )

    @staticmethod
    def _capacity(tokenizer: Any, config: Any) -> int:
        """The most tokens the tokenizer and the position table allow, or ``_NO_LIMIT``."""
        caps = [_NO_LIMIT]
        declared = getattr(tokenizer, "model_max_length", None)
        if isinstance(declared, int) and 0 < declared < _NO_LIMIT:
            caps.append(declared)
        positions = getattr(config, "max_position_embeddings", None)
        if isinstance(positions, int) and positions > 0:
            if getattr(config, "model_type", None) in _OFFSET_POSITION_MODEL_TYPES:
                # RoBERTa-style embeddings number positions from padding_idx + 1.
                positions -= int(getattr(config, "pad_token_id", 1) or 0) + 1
            caps.append(positions)
        return min(caps)

    @staticmethod
    def _read_head(config: Any) -> tuple[tuple[str, ...], bool]:
        """Return the class names and whether each class takes a sigmoid (multi-label or one class)."""
        problem_type = getattr(config, "problem_type", None)
        if problem_type == "regression":
            raise ValueError("Regression heads are not supported: their outputs are not class probabilities")
        if problem_type not in (None, "single_label_classification", "multi_label_classification"):
            raise ValueError(f"Unsupported problem_type {problem_type!r}")
        num_labels = int(getattr(config, "num_labels", 0) or 0)
        id2label = getattr(config, "id2label", None) or {}
        names: list[str] = []
        for index in range(num_labels):
            name = id2label.get(index, id2label.get(str(index)))
            if not isinstance(name, str) or not name:
                raise ValueError(f"config.id2label has no name for class {index}")
            names.append(name)
        if not names:
            raise ValueError("The checkpoint declares no classes (config.num_labels)")
        if len(set(names)) != len(names):
            raise ValueError("config.id2label names must be unique")
        return tuple(names), problem_type == "multi_label_classification" or num_labels == 1

    def _metering_max_length(self) -> int | None:
        # The clamped window, not the requested max_seq_length, is what the model reads.
        return self._max_length or None

    def _selected_classes(self, labels: list[str] | None) -> list[int] | None:
        if labels is None:
            return None
        if not isinstance(labels, list) or not labels:
            raise InvalidInputError("labels must be a non-empty list of the model's class names")
        if len(labels) > MAX_EXTRACT_LABELS:
            raise InvalidInputError(f"A request may carry at most {MAX_EXTRACT_LABELS} labels")
        selected: list[int] = []
        for label in labels:
            selected.append(self._class_index("Label", label))
        if len(set(selected)) != len(selected):
            raise InvalidInputError("labels must be unique")
        return selected

    def _class_index(self, kind: str, name: Any) -> int:
        index = self._label_index.get(name) if isinstance(name, str) else None
        if index is None:
            known = ", ".join(_quoted(label) for label in self._labels[:_MAX_LISTED_LABELS])
            more = len(self._labels) - _MAX_LISTED_LABELS
            raise InvalidInputError(
                f"{kind} {_quoted(name)} is not one of this model's classes ({known}"
                f"{f' and {more} more' if more > 0 else ''}). "
                "Fixed-head classifiers score only the classes they were trained on."
            )
        return index

    def _questions(self, schema: Any) -> list[tuple[str, int]]:
        """Each predicate question's id and the class its ``name`` (its id when absent) selects."""
        if not isinstance(schema, Mapping) or not 1 <= len(schema) <= MAX_EXTRACT_LABELS:
            raise InvalidInputError(f"output_schema must map 1 to {MAX_EXTRACT_LABELS} question ids to questions")
        questions: list[tuple[str, int]] = []
        for qid, question in schema.items():
            if not isinstance(question, Mapping) or set(question) - {"type", "name", "instructions", "criteria"}:
                raise InvalidInputError("A question is an object of type, name, instructions and criteria")
            if question.get("type") != "noul" or question.get("criteria") is not None:
                raise InvalidInputError("This classifier answers predicate questions only")
            questions.append((qid, self._class_index("Question name", question.get("name", qid))))
        return questions

    @staticmethod
    def _error_on_overflow(options: dict[str, Any] | None) -> bool:
        opts = options or {}
        unknown = sorted(str(key) for key in opts if key not in _OPTIONS)
        if unknown:
            message = f"Unsupported option(s) {', '.join(_quoted(key) for key in unknown[:8])}"
            raise InvalidInputError(f"{message}. This classifier takes only overflow_policy")
        policy = opts.get("overflow_policy", DEFAULT_OVERFLOW_POLICY)
        if policy not in VALID_OVERFLOW_POLICIES:
            raise InvalidInputError(f"overflow_policy must be one of {', '.join(sorted(VALID_OVERFLOW_POLICIES))}")
        return policy == "error"

    def _encode(self, texts: list[str]) -> tuple[list[dict[str, list[int]]], list[bool]]:
        """Model inputs truncated to the window, and whether each whole text overflowed it."""
        tokenizer = self._tokenizer
        if tokenizer is None:
            raise RuntimeError(ERR_NOT_LOADED)
        if not texts:
            return [], []
        window = self._max_length
        # One token past the window shows whether a text overflows it. Only
        # those texts are tokenized again, at the window, as the pipeline does.
        with self._tokenizer_guard():
            rows = _rows(tokenizer(texts, truncation=True, max_length=window + 1, return_attention_mask=False))
            overflowed = [len(row["input_ids"]) > window for row in rows]
            long = [i for i, over in enumerate(overflowed) if over]
            if long:
                again = tokenizer(
                    [texts[i] for i in long], truncation=True, max_length=window, return_attention_mask=False
                )
                for i, row in zip(long, _rows(again), strict=True):
                    rows[i] = row
        return rows, overflowed

    def _forward(self, rows: list[dict[str, list[int]]]) -> torch.Tensor:
        """Logits for every row, in float32, run longest first in padded-token-budgeted chunks."""
        tokenizer = self._tokenizer
        if tokenizer is None:
            raise RuntimeError(ERR_NOT_LOADED)
        fill = {"input_ids": self._pad_token_id, "token_type_ids": tokenizer.pad_token_type_id, "attention_mask": 0}
        lengths = [len(row["input_ids"]) for row in rows]
        order = sorted(range(len(rows)), key=lambda r: lengths[r], reverse=True)
        logits = torch.empty((len(rows), len(self._labels)), dtype=torch.float32)
        for start, count in _chunks([lengths[r] for r in order], self._max_forward_tokens):
            longest = lengths[order[start]]
            chunk = order[start : start + count]
            batch = {key: torch.full((count, longest), fill[key]) for key in [*rows[chunk[0]], "attention_mask"]}
            for j, r in enumerate(chunk):
                n = lengths[r]
                span = slice(longest - n, None) if tokenizer.padding_side == "left" else slice(None, n)
                for key, values in {**rows[r], "attention_mask": [1] * n}.items():
                    batch[key][j, span] = torch.tensor(values)
            with torch.inference_mode():
                out = self._model(**{key: value.to(self._device) for key, value in batch.items()})
            logits[chunk] = out.logits.float().cpu()
        return logits

    def extract(
        self,
        items: list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        prepared_items: list[Any] | None = None,
    ) -> ExtractOutput:
        """Score every item against the checkpoint's classes, or answer ``output_schema``'s questions."""
        _ = prepared_items
        self._check_loaded()
        if instruction is not None:
            raise InvalidInputError("A fixed-head classifier takes no instruction")
        if output_schema is not None and labels is not None:
            raise InvalidInputError("Supply either labels or output_schema questions, not both")
        questions = None if output_schema is None else self._questions(output_schema)
        selected = self._selected_classes(labels)
        error_on_overflow = self._error_on_overflow(options)

        errors: list[ExtractItemError | None] = [None] * len(items)
        refusals: dict[int, dict[str, Any]] = {}
        readable: list[int] = []
        for i, item in enumerate(items):
            if not isinstance(item.text, str):
                errors[i] = ExtractItemError(code=ErrorCode.INVALID_INPUT.value, message="Item must have text")
            elif questions is not None and refuses_segment(item, None):
                error = ExtractItemError(
                    code=ErrorCode.INVALID_INPUT.value, message="This model has no segments; omit segment"
                )
                errors[i], refusals[i] = error, input_error_answer(error, item, None, None)
            else:
                readable.append(i)
        rows, overflowed = self._encode([items[i].text or "" for i in readable])
        kept: list[int] = []
        kept_rows: list[dict[str, list[int]]] = []
        for i, row, overflow in zip(readable, rows, overflowed, strict=True):
            if not row["input_ids"]:
                errors[i] = ExtractItemError(code=ErrorCode.INVALID_INPUT.value, message="The text has no tokens")
                continue
            if overflow and error_on_overflow:
                message = f"The text does not fit in the model's {self._max_length}-token window"
                errors[i] = ExtractItemError(code=ErrorCode.INPUT_TOO_LONG.value, message=message)
                continue
            kept.append(i)
            kept_rows.append(row)

        classifications: list[list[Classification]] = [[] for _ in items]
        data: list[dict[str, Any]] = [{} for _ in items]
        counts = [0] * len(items)
        if kept_rows:
            logits = self._forward(kept_rows)
            scores = torch.sigmoid(logits) if self._sigmoid else torch.softmax(logits, dim=-1)
            for i, row, item_scores in zip(kept, kept_rows, scores.tolist(), strict=True):
                if questions is None:
                    classifications[i] = self._rank(item_scores, selected)
                else:
                    data[i] = {qid: self._predicate(item_scores, index) for qid, index in questions}
                counts[i] = len(row["input_ids"])
        for i, answer in refusals.items():
            data[i] = {qid: dict(answer) for qid, _ in questions or ()}
        return ExtractOutput(
            entities=[[] for _ in items],
            classifications=classifications if questions is None else None,
            data=data if questions is not None else None,
            errors=errors if any(error is not None for error in errors) else None,
            input_token_counts=counts,
        )

    def _predicate(self, scores: list[float], index: int) -> dict[str, Any]:
        """A predicate answer for class ``index``.

        A softmax head picks one class, so ``answer`` is true for its most probable class only, the
        lowest index on a tie. A sigmoid head scores each class on its own, so it is true above 0.5.
        """
        p = float(scores[index])
        if self._sigmoid:
            answer = p > 0.5
        else:
            answer = index == max(range(len(scores)), key=lambda i: (scores[i], -i))
        return {"type": "noul", "noul": p, "answer": answer, "confidence": max(p, 1.0 - p)}

    def _rank(self, scores: list[float], selected: list[int] | None) -> list[Classification]:
        indices = range(len(self._labels)) if selected is None else selected
        ranked = sorted(indices, key=lambda i: (-scores[i], i))
        return [Classification(label=self._labels[i], score=float(scores[i])) for i in ranked]


def _chunks(lengths: list[int], budget: int) -> list[tuple[int, int]]:
    """Split rows sorted longest first into (start, count) forward passes of at most ``budget`` padded tokens."""
    chunks: list[tuple[int, int]] = []
    start = 0
    while start < len(lengths):
        if lengths[start] > budget:
            raise ValueError(f"A {lengths[start]}-token row exceeds the {budget}-token forward budget")
        count = min(budget // max(1, lengths[start]), len(lengths) - start)
        chunks.append((start, count))
        start += count
    return chunks


def _rows(encoding: Any) -> list[dict[str, list[int]]]:
    """Each row's ``input_ids``, with its ``token_type_ids`` when the tokenizer returns them."""
    keys = [key for key in ("input_ids", "token_type_ids") if key in encoding]
    return [{key: list(encoding[key][i]) for key in keys} for i in range(len(encoding["input_ids"]))]


def _quoted(value: object) -> str:
    text = _REPR.repr(value)
    return text if len(text) <= _MAX_QUOTED_CHARS else f"{text[: _MAX_QUOTED_CHARS - 3]}..."
