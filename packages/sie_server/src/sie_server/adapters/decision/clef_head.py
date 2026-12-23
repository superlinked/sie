"""Clef's joint schema head over the hidden states of a packed batch of rows.

The published head (``JointSchemaHead`` in Cloudflare/clef-flash's ``joint_schema_model.py``) reads one row at a time.
This one has the same modules, so ``joint_head.safetensors`` loads strictly, and the same arithmetic, but it scores
every option of every question of every row in one call: attention runs over padded rows with masks, and everything
else over flat lists of questions and options.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

# The largest scale that the published head applies to a cosine similarity.
_MAX_LOG_SCALE = math.log(100.0)


@dataclass(frozen=True)
class Field:
    """One question in a row: its instruction's token span, and each option's in prompt order.

    ``order`` holds the index in ``Question.keys`` that each prompt option answers.
    """

    kind: int
    span: tuple[int, int]
    options: tuple[tuple[int, int], ...]
    order: tuple[int, ...]

    def shifted(self, offset: int) -> Field:
        return Field(
            self.kind,
            (self.span[0] + offset, self.span[1] + offset),
            tuple((start + offset, end + offset) for start, end in self.options),
            self.order,
        )


def _slots(counts: Sequence[int]) -> list[int]:
    """Each entry's position in a ``[len(counts), max(counts)]`` grid filled row by row."""
    width = max(counts)
    return [row * width + column for row, count in enumerate(counts) for column in range(count)]


@dataclass(frozen=True)
class Grid:
    """Flat entries of several groups as one padded row per group."""

    rows: int
    width: int
    slots: torch.Tensor
    # True where a row has no entry; None when every row is full.
    empty: torch.Tensor | None

    def pad(self, values: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        size = self.rows * self.width
        if self.empty is None:
            return values.view(self.rows, self.width, *values.shape[1:])
        padded = values.new_full((size, *values.shape[1:]), fill)
        return padded.index_copy_(0, self.slots, values).view(self.rows, self.width, *values.shape[1:])

    def flat(self, padded: torch.Tensor) -> torch.Tensor:
        return padded.flatten(0, 1)[self.slots]


@dataclass(frozen=True)
class HeadLayout:
    """Where the questions and options of a packed batch are, as index tensors on the head's device."""

    tokens: Grid
    options: Grid
    fields: Grid
    # Options of each question, for the softmax that pools a question's options.
    choices: Grid
    last: torch.Tensor
    kinds: torch.Tensor
    row_of_field: torch.Tensor
    field_of_option: torch.Tensor
    field_tokens: torch.Tensor
    field_starts: torch.Tensor
    option_tokens: torch.Tensor
    option_starts: torch.Tensor

    @classmethod
    def build(cls, lengths: Sequence[int], rows: Sequence[Sequence[Field]], device: str | torch.device) -> HeadLayout:
        """The layout of rows of ``lengths`` tokens, packed in order; every index goes to ``device`` in one copy."""
        starts = [0, *itertools.accumulate(lengths)]
        fields = [field.shifted(start) for start, row in zip(starts, rows) for field in row]
        spans = [span for field in fields for span in field.options]
        counts = [len(field.options) for field in fields]
        grids = {
            "tokens": list(lengths),
            "options": [sum(len(field.options) for field in row) for row in rows],
            "fields": [len(row) for row in rows],
            "choices": counts,
        }
        parts: dict[str, list[int]] = {name: _slots(sizes) for name, sizes in grids.items()}
        parts |= {
            "last": [end - 1 for end in starts[1:]],
            "kinds": [field.kind for field in fields],
            "row_of_field": [index for index, row in enumerate(rows) for _ in row],
            "field_of_option": [index for index, count in enumerate(counts) for _ in range(count)],
            "field_tokens": [token for field in fields for token in range(*field.span)],
            "field_starts": _starts([field.span for field in fields]),
            "option_tokens": [token for span in spans for token in range(*span)],
            "option_starts": _starts(spans),
        }
        flat = torch.tensor(list(itertools.chain.from_iterable(parts.values())), dtype=torch.long)
        if torch.device(device).type == "cuda":
            flat = flat.pin_memory().to(device, non_blocking=True)
        else:
            flat = flat.to(device)
        index = dict(zip(parts, flat.split([len(part) for part in parts.values()]), strict=True))
        return cls(
            tokens=_grid(grids["tokens"], index["tokens"]),
            options=_grid(grids["options"], index["options"]),
            fields=_grid(grids["fields"], index["fields"]),
            choices=_grid(grids["choices"], index["choices"]),
            **{name: positions for name, positions in index.items() if name not in grids},
        )


def _starts(spans: Sequence[tuple[int, int]]) -> list[int]:
    return [0, *itertools.accumulate(end - start for start, end in spans)][:-1]


def _grid(sizes: Sequence[int], slots: torch.Tensor) -> Grid:
    rows, width = len(sizes), max(sizes)
    empty = None
    if min(sizes) < width:
        empty = torch.ones(rows * width, dtype=torch.bool, device=slots.device)
        empty = empty.index_fill_(0, slots, False).view(rows, width)
    return Grid(rows, width, slots, empty)


def _span_means(values: torch.Tensor, starts: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The mean of each run of ``values`` that begins at ``starts``, summed in float32."""
    every = torch.arange(values.shape[0], device=values.device)
    return F.embedding_bag(every, values.float(), starts, mode="mean").to(dtype)


class EvidenceRoutingLayer(torch.nn.Module):
    """Options read the row's tokens."""

    def __init__(self, width: int, heads: int, feedforward: int) -> None:
        super().__init__()
        self.query_norm = torch.nn.LayerNorm(width)
        self.memory_norm = torch.nn.LayerNorm(width)
        self.attention = torch.nn.MultiheadAttention(width, heads, batch_first=True)
        self.feedforward_norm = torch.nn.LayerNorm(width)
        self.feedforward = torch.nn.Sequential(
            torch.nn.Linear(width, feedforward),
            torch.nn.GELU(),
            # The checkpoint numbers the published head's dropout.
            torch.nn.Identity(),
            torch.nn.Linear(feedforward, width),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor, empty: torch.Tensor | None) -> torch.Tensor:
        memory = self.memory_norm(memory)
        routed, _ = self.attention(self.query_norm(queries), memory, memory, key_padding_mask=empty, need_weights=False)
        queries = queries + routed
        return queries + self.feedforward(self.feedforward_norm(queries))


class JointSchemaHead(torch.nn.Module):
    def __init__(
        self, hidden_size: int, width: int, routing_layers: int, layers: int, heads: int, feedforward: int
    ) -> None:
        super().__init__()
        self.hidden_norm = torch.nn.LayerNorm(hidden_size)
        self.memory_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.question_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.option_question_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.global_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.option_context_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.option_lexical_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.type_embedding = torch.nn.Embedding(3, width)
        self.evidence_layers = torch.nn.ModuleList(
            [EvidenceRoutingLayer(width, heads, feedforward) for _ in range(routing_layers)]
        )
        self.option_summary_norm = torch.nn.LayerNorm(width)
        self.layers = torch.nn.ModuleList(
            [
                torch.nn.TransformerDecoderLayer(
                    d_model=width,
                    nhead=heads,
                    dim_feedforward=feedforward,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            ]
        )
        self.field_norm = torch.nn.LayerNorm(width)
        self.option_norm = torch.nn.LayerNorm(width)
        self.residual_scorer = torch.nn.Sequential(
            torch.nn.Linear(width * 4, width),
            torch.nn.GELU(),
            torch.nn.Identity(),
            torch.nn.Linear(width, 1),
        )
        self.prior_logit_scale = torch.nn.Parameter(torch.zeros(()))
        self.joint_logit_scale = torch.nn.Parameter(torch.zeros(()))
        self.residual_gate = torch.nn.Parameter(torch.zeros(()))

    def forward(
        self, hidden: torch.Tensor, ids: torch.Tensor, layout: HeadLayout, output_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """Logits of every option in the batch, in row, question and prompt order.

        ``hidden`` (``[T, H]``) are the backbone's final hidden states of the packed rows and ``ids`` (``[T]``) their
        tokens; ``output_embeddings`` is the backbone's LM head.
        """
        dtype = self.memory_projection.weight.dtype
        hidden = self.hidden_norm(hidden.to(dtype))
        memory = layout.tokens.pad(self.memory_projection(hidden))
        last = hidden[layout.last]
        questions = _span_means(hidden[layout.field_tokens], layout.field_starts, dtype)
        contexts = _span_means(hidden[layout.option_tokens], layout.option_starts, dtype)
        lexical = _span_means(output_embeddings[ids[layout.option_tokens]], layout.option_starts, dtype)

        routed = layout.options.pad(
            self.option_context_projection(contexts)
            + self.option_lexical_projection(lexical)
            + self.option_question_projection(questions)[layout.field_of_option]
        )
        for layer in self.evidence_layers:
            routed = layer(routed, memory, layout.tokens.empty)
        routed = layout.options.flat(routed)

        base = self.question_projection(questions)
        match = (routed * base[layout.field_of_option]).sum(-1) / math.sqrt(routed.shape[-1])
        weights = torch.softmax(layout.choices.pad(match, float("-inf")), dim=-1)
        summaries = (weights.unsqueeze(-1) * layout.choices.pad(routed)).sum(1)
        fields = layout.fields.pad(
            base
            + self.option_summary_norm(summaries)
            + self.global_projection(last)[layout.row_of_field]
            + self.type_embedding(layout.kinds)
        )
        for layer in self.layers:
            fields = layer(
                fields,
                memory,
                tgt_key_padding_mask=layout.fields.empty,
                memory_key_padding_mask=layout.tokens.empty,
            )
        field = self.field_norm(layout.fields.flat(fields))[layout.field_of_option]

        anchor = F.normalize(questions + last[layout.row_of_field], dim=-1)[layout.field_of_option]
        prior = _scale(self.prior_logit_scale) * (F.normalize(lexical, dim=-1) * anchor).sum(-1)
        options = self.option_norm(routed)
        features = torch.cat([field, options, field * options, torch.abs(field - options)], dim=-1)
        joint = _scale(self.joint_logit_scale) * F.cosine_similarity(field, options, dim=-1)
        joint = joint + self.residual_scorer(features).squeeze(-1)
        return prior + torch.sigmoid(self.residual_gate) * joint


def _scale(logarithm: torch.Tensor) -> torch.Tensor:
    return logarithm.clamp(max=_MAX_LOG_SCALE).exp()


def load_head(config: dict[str, Any], weights: dict[str, torch.Tensor], hidden_size: int) -> JointSchemaHead:
    """The head that ``joint_head_config.json`` describes, holding exactly ``joint_head.safetensors``."""
    expected = {"hidden_size", "width", "routing_layers", "layers", "heads", "feedforward"}
    if set(config) - {"dropout"} != expected or any(type(config[key]) is not int for key in expected):
        raise ValueError("Unsupported joint head configuration")
    if config["hidden_size"] != hidden_size:
        raise ValueError(f"The joint head reads hidden_size {config['hidden_size']}, the backbone has {hidden_size}")
    with torch.device("meta"):
        head = JointSchemaHead(**{key: config[key] for key in expected})
    head.load_state_dict(weights, strict=True, assign=True)
    return head.requires_grad_(False).eval()
