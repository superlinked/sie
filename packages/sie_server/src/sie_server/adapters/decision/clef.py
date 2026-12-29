"""Clef typed decisions: one row per item holds the state and every question, and a joint head scores all options.

The backbone is a causal Qwen3.5. ``clef_head`` reads its final hidden states of the whole row: the mean over each
question's instruction and over each option, and by attention every token of the state. The questions of an item are
therefore not independent: adding or changing one can change another's probabilities.

Model YAML (``adapter_options.loadtime``):

- ``linear``: ``bf16``, or ``fp8_triton`` (FP8 weights and activations with per-channel and per-token scales);
- ``packed``: ``false`` runs the backbone with Transformers, one padded row per item, as does any device but CUDA;
  unset, CUDA runs the packed kernels of ``_qwen3_5_fast`` when they are installed; ``true`` requires them;
- ``max_forward_tokens``: tokens per forward, the longest row times the number of rows;
- ``clean_text``: put an item's state into plain letters before tokenizing (see ``text_cleanup``); off by default,
  because it changes what the model reads.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import torch

from sie_server.adapters._checkpoint import resolve_checkpoint
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ERR_NOT_LOADED, ComputePrecision
from sie_server.adapters.decision.base import MAX_ITEM_TOKENS, DecisionBatchAdapter, Row
from sie_server.adapters.decision.clef_head import Field, HeadLayout, JointSchemaHead, load_head
from sie_server.adapters.decision.questions import MAX_QUESTION_CHARS, Question, describe, neutralize
from sie_server.adapters.decision.text_cleanup import clean_text
from sie_server.types.inputs import InvalidInputError, Item

logger = logging.getLogger(__name__)

_FILES = (
    "config.json",
    "joint_head.safetensors",
    "joint_head_config.json",
    "model*.safetensors",
    "model*.safetensors.index.json",
    "tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template*",
)
_PREFIX = (
    "<|im_start|>system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly "
    "one of that field's allowed options.<|im_end|>\n<|im_start|>user\nSTATE:\n"
)
_SUFFIX = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
_KINDS = {"noul": 0, "choice": 1, "score": 2}
_NOUL = {
    "true": "The proposition is true or the answer is yes.",
    "false": "The proposition is false or the answer is no.",
}
# Question sets whose tokens are kept; requests to one deployment repeat theirs.
_MAX_SCHEMAS = 64
# The first GPU generation with FP8 kernels in Triton (Ada).
_FP8_CAPABILITY = (8, 9)


@dataclass(frozen=True)
class Schema:
    """A question set's tokens, the same for every item, with spans that count from its first token."""

    prefix: list[int]
    ids: list[int]
    suffix: list[int]
    fields: tuple[Field, ...]


@dataclass
class ClefRow(Row):
    fields: tuple[Field, ...] = ()


def render(value: Any, limit: int = MAX_QUESTION_CHARS) -> str:
    """The checkpoint's JSON form of a value: compact, keys sorted; text stays as it is."""
    text = describe(value, limit)
    if isinstance(value, str):
        return text
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _in_plain_letters(value: Any) -> Any:
    """``value`` with every text in it cleaned on its own: JSON's escapes and an object's keys are not its text."""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, dict):
        return {key: _in_plain_letters(item) for key, item in value.items()}
    return [_in_plain_letters(item) for item in value] if isinstance(value, list) else value


def _options(question: Question) -> list[tuple[int, Any]]:
    """``(index in question.keys, description)`` in prompt order: true before false, choices sorted by key."""
    criteria = question.source.get("criteria") or {}
    if question.kind == "noul":
        described = {**_NOUL, **criteria}
        return [(question.keys.index(key), described[key]) for key in ("true", "false")]
    if question.kind == "choice":
        return [(question.keys.index(key), criteria[key]) for key in sorted(question.keys)]
    return list(enumerate(criteria))


class Encoder:
    """The checkpoint's prompt over one tokenizer.

    Pieces are tokenized one by one, as the checkpoint was trained, so no token crosses a span's edge and no special
    token can be spelled across one. The published encoder reads special tokens in a value as such; here they stay
    text. ``all_special_tokens`` is not enough to find them: this checkpoint's leaves out ``<|im_start|>``.
    """

    def __init__(self, tokenizer: Any, *, clean_text: bool = False) -> None:
        self.tokenizer = tokenizer
        self.clean_text = clean_text
        special = {str(token) for token in tokenizer.all_special_tokens}
        special |= {str(token) for token in tokenizer.added_tokens_decoder.values() if token.special}
        self.escapes = sorted(special, key=lambda token: (-len(token), token))

    def _content(self, text: str) -> str:
        return neutralize(text, self.escapes)

    def schema(self, questions: tuple[Question, ...]) -> Schema:
        pieces = [_PREFIX, _SUFFIX, "\n\nSCHEMA FIELDS:\n"]
        marks: list[tuple[int, list[int], tuple[int, ...]]] = []
        for number, question in enumerate(questions, 1):
            instructions = question.source.get("instructions")
            if instructions is None or instructions == "":
                instructions = question.id
            name = self._content(question.id)
            pieces.append(f"\nFIELD {number}\nID: {name}\nTYPE: {question.kind}\nINSTRUCTION: ")
            instruction = len(pieces)
            pieces += [self._content(render(instructions)), "\nALLOWED OPTIONS:\n"]
            options, order = [], []
            for option, (key, description) in enumerate(_options(question), 1):
                meaning = {"option_id": question.keys[key]}
                if description is not None:
                    meaning["description"] = description
                pieces.append(f"OPTION {option}: ")
                options.append(len(pieces))
                order.append(key)
                pieces += [self._content(render(meaning, 2 * MAX_QUESTION_CHARS)), "\n"]
            pieces.append("END FIELD\n")
            marks.append((instruction, options, tuple(order)))
        encoded = self.tokenizer(pieces, add_special_tokens=False)["input_ids"]
        ids: list[int] = []
        spans = [(0, 0), (0, 0)]
        for piece in encoded[2:]:
            spans.append((len(ids), len(ids) + len(piece)))
            ids += piece
        fields = tuple(
            Field(_KINDS[question.kind], spans[instruction], tuple(spans[option] for option in options), order)
            for question, (instruction, options, order) in zip(questions, marks, strict=True)
        )
        if any(start == end for field in fields for start, end in (field.span, *field.options)):
            raise InvalidInputError("A question's instructions and options must hold at least one token")
        return Schema(encoded[0], ids, encoded[1], fields)

    def row(self, state: Any, schema: Schema, limit: int = 16384 * 64) -> tuple[list[int], tuple[Field, ...]]:
        """An item's token ids, and where its questions are in them. ``limit`` bounds the state's characters."""
        if self.clean_text:
            describe(state, limit)
            try:
                state = _in_plain_letters(state)
            except RecursionError as exc:
                raise InvalidInputError("Decision content is nested too deeply") from exc
        text = self._content(render(state, limit))
        ids = schema.prefix + self.tokenizer(text, add_special_tokens=False)["input_ids"]
        offset = len(ids)
        return ids + schema.ids + schema.suffix, tuple(field.shifted(offset) for field in schema.fields)


class _NativeBackbone:
    """The Transformers text model, one right-padded row per item."""

    def __init__(self, directory: Path, device: str, dtype: torch.dtype) -> None:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (  # ty: ignore[unresolved-import]
            Qwen3_5ForConditionalGeneration,
        )

        from sie_server.adapters.decision.qwen import _strict_load

        model = _strict_load(Qwen3_5ForConditionalGeneration, directory, device, dtype)
        self.text = model.model.language_model.requires_grad_(False).eval()
        self.output_embeddings = model.lm_head.weight.detach()
        self.device = device

    def hidden_states(self, rows: Sequence[Sequence[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(map(len, rows))
        ids = torch.tensor([[*row, *[0] * (width - len(row))] for row in rows], device=self.device)
        present = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows], device=self.device)
        hidden = self.text(input_ids=ids, attention_mask=present, use_cache=False).last_hidden_state
        kept = present.bool()
        return hidden[kept], ids[kept]


class _PackedBackbone:
    """The packed Qwen3.5 kernels; every row runs without padding."""

    def __init__(self, directory: Path, device: str, linear: str, max_tokens: int) -> None:
        from sie_server.adapters import _qwen3_5_fast as fast

        self.engine = fast.Engine(fast.Model(directory, None, device, linear))
        self.output_embeddings = self.engine.m.head
        with torch.inference_mode():
            self.engine.prime(max_tokens)
        # Tuning tries every row count, and the allocator keeps a block for each: about 50 GB with FP8.
        torch.cuda.empty_cache()

    def hidden_states(self, rows: Sequence[Sequence[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.engine.hidden_states(rows)


def _missing_kernels() -> str | None:
    try:
        import flash_attn  # ty: ignore[unresolved-import]
        import triton  # ty: ignore[unresolved-import]
    except ImportError as error:
        return str(error)
    return None


class ClefDecisionAdapter(DecisionBatchAdapter):
    """Answer every typed question about an item from one forward over its joint row."""

    spec: ClassVar[AdapterSpec] = AdapterSpec(
        inputs=("text",),
        outputs=("json",),
        unload_fields=("_backbone", "_head", "_tokenizer", "_encoder"),
        surfaces=("decisions",),
    )
    max_forward_rows = None

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        linear: str = "bf16",
        packed: bool | None = None,
        max_seq_length: int | None = None,
        max_forward_tokens: int = 16384,
        clean_text: bool = False,
        compute_precision: ComputePrecision = "bfloat16",
        revision: str | None = None,
        **kwargs: Any,
    ) -> None:
        _ = kwargs
        if linear not in ("bf16", "fp8_triton"):
            raise ValueError("linear must be bf16 or fp8_triton")
        if packed is not None and type(packed) is not bool:
            raise ValueError("packed must be a boolean or None")
        if type(clean_text) is not bool:
            raise ValueError("clean_text must be true or false")
        if compute_precision not in ("bfloat16", "float32"):
            raise ValueError("Clef decisions require bfloat16 or float32")
        if compute_precision == "float32" and (packed or linear != "bf16"):
            raise ValueError("The packed kernels run in bfloat16; float32 needs packed unset or false and linear bf16")
        if linear == "fp8_triton" and packed is False:
            raise ValueError("linear fp8_triton needs the packed kernels")
        if max_seq_length is None:
            max_seq_length = 16384
        if type(max_seq_length) is not int or not 1 <= max_seq_length <= 16384:
            raise ValueError("Clef max_seq_length must be between 1 and 16384")
        if type(max_forward_tokens) is not int or not max_seq_length <= max_forward_tokens <= MAX_ITEM_TOKENS:
            raise ValueError("max_forward_tokens must cover one full row and be at most 32768")
        self._model_name_or_path, self._revision = str(model_name_or_path), revision
        self._linear, self._compute_precision = linear, compute_precision
        self._packed = True if linear == "fp8_triton" else packed
        self._max_seq_length, self._max_forward_tokens = max_seq_length, max_forward_tokens
        self._clean_text = clean_text
        self._backbone: _NativeBackbone | _PackedBackbone | None = None
        self._head: JointSchemaHead | None = None
        self._tokenizer: Any = None
        self._encoder: Encoder | None = None
        self._device: str | None = None
        self._footprint = 0
        self._schemas: OrderedDict[str, Schema] = OrderedDict()
        self._schemas_lock = threading.Lock()

    def _runs_packed(self, device: str) -> bool:
        """Whether ``device`` runs the packed kernels; raises when they are required and cannot."""
        if not device.startswith("cuda"):
            if self._packed:
                raise ValueError("Clef's packed kernels run on CUDA devices only")
            return False
        if self._packed is False or self._compute_precision == "float32":
            return False
        missing = _missing_kernels()
        if missing is not None:
            if self._packed:
                raise RuntimeError(f"Clef's packed kernels need FlashAttention and Triton: {missing}")
            logger.info("Packed Qwen3.5 kernels unavailable (%s); running the Transformers backbone", missing)
            return False
        if self._linear == "fp8_triton" and torch.cuda.get_device_capability(device) < _FP8_CAPABILITY:
            raise ValueError("linear fp8_triton needs a GPU of CUDA compute capability 8.9 (Ada) or newer")
        return True

    def load(self, device: str) -> None:
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        packed = self._runs_packed(device)
        reserved = torch.cuda.memory_reserved(device) if device.startswith("cuda") else 0
        directory = resolve_checkpoint(self._model_name_or_path, revision=self._revision, allow_patterns=_FILES)
        install_transformers_security_fixes()
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
        config = json.loads((directory / "config.json").read_text())
        dtype = self._resolve_dtype() if device.startswith("cuda") else torch.float32
        head = load_head(
            json.loads((directory / "joint_head_config.json").read_text()),
            load_file(str(directory / "joint_head.safetensors"), device=device),
            config.get("text_config", config)["hidden_size"],
        ).float()  # closer to a float32 model than the head in bf16, for about a millisecond per call
        backbone = (
            _PackedBackbone(directory, device, self._linear, self._max_forward_tokens)
            if packed
            else _NativeBackbone(directory, device, dtype)
        )
        with self._schemas_lock:
            self._schemas.clear()
        self._head, self._backbone, self._device = head, backbone, device
        self._tokenizer, self._encoder = tokenizer, Encoder(tokenizer, clean_text=self._clean_text)
        if device.startswith("cuda"):
            # The first forwards build kernels and allocator blocks; a request should not wait for them.
            schema = {"warm up": {"type": "choice", "criteria": {"a": "first", "b": "second"}}}
            for words in (8, 256, 2048):
                self.extract([Item(text="warm up " * words)] * 2, output_schema=schema)
            self._footprint = torch.cuda.memory_reserved(device) - reserved
        elif isinstance(backbone, _NativeBackbone):
            weights = [backbone.output_embeddings, *backbone.text.parameters(), *head.parameters()]
            self._footprint = sum(weight.nbytes for weight in weights)

    def memory_footprint(self) -> int:
        """Device memory the load and warm-up reserved; off CUDA, the weights."""
        return self._footprint if self._backbone is not None else 0

    def unload(self) -> None:
        with self._schemas_lock:
            self._schemas.clear()
        self._footprint = 0
        super().unload()

    def _check_decision_loaded(self) -> None:
        if self._backbone is None or self._head is None or self._encoder is None:
            raise RuntimeError(ERR_NOT_LOADED)

    def _schema(self, encoder: Encoder, questions: tuple[Question, ...]) -> Schema:
        """The question set's tokens, kept for the next request that asks it. Called under the tokenizer guard."""
        key = json.dumps([[question.id, question.source] for question in questions], ensure_ascii=False)
        with self._schemas_lock:
            schema = self._schemas.get(key)
            if schema is not None:
                self._schemas.move_to_end(key)
                return schema
        schema = encoder.schema(questions)
        with self._schemas_lock:
            self._schemas[key] = schema
            if len(self._schemas) > _MAX_SCHEMAS:
                self._schemas.popitem(last=False)
        return schema

    def _item_rows(self, index: int, item: Item, questions: tuple[Question, ...]) -> list[Row]:
        encoder = self._encoder
        if encoder is None:
            raise RuntimeError(ERR_NOT_LOADED)
        state = self._raw_state(item)
        with self._tokenizer_guard():
            ids, fields = encoder.row(state, self._schema(encoder, questions), self._max_seq_length * 64)
        return [ClefRow(index, questions, {"input_ids": torch.tensor(ids, dtype=torch.long)}, fields=fields)]

    def _forward(self, rows: list[Row]) -> list[list[float]]:
        self._check_decision_loaded()
        backbone, head = self._backbone, self._head
        if backbone is None or head is None:
            raise RuntimeError(ERR_NOT_LOADED)
        joint = [row for row in rows if isinstance(row, ClefRow)]
        layout = HeadLayout.build([row.length for row in joint], [row.fields for row in joint], self._device or "cpu")
        with torch.inference_mode():
            hidden, ids = backbone.hidden_states([row.inputs["input_ids"].tolist() for row in joint])
            logits = head(hidden, ids, layout, backbone.output_embeddings).float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("Decision head returned nonfinite logits")
        fields = [field for row in joint for field in row.fields]
        answers = []
        for field, values in zip(fields, logits.split([len(field.options) for field in fields]), strict=True):
            probabilities = [0.0] * len(field.order)
            for key, probability in zip(field.order, values.softmax(-1).tolist(), strict=True):
                probabilities[key] = probability
            answers.append(probabilities)
        return answers
