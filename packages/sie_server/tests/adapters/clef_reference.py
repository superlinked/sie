"""The published encoder and joint schema head of Cloudflare/clef-flash, as the oracle for the adapter's own.

Adapted from ``joint_schema_model.py`` (Apache-2.0) at
https://huggingface.co/Cloudflare/clef-flash/tree/22b75507981345858dd152fbd9a6f8c0c4068b0a: text records only, one
record per head call, and formatted for this repository. The token order, the spans and the arithmetic are unchanged.
"""

import json
import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

SYSTEM_PROMPT = (
    "Read the complete state and schema. Decide every field jointly. Each answer "
    "must be exactly one of that field's allowed options."
)
QUESTION_TYPES = {"noul": 0, "choice": 1, "score": 2}


def render(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def question_options(question):
    if question["type"] == "noul":
        criteria = {
            "true": "The proposition is true or the answer is yes.",
            "false": "The proposition is false or the answer is no.",
        }
        criteria.update(question.get("criteria") or {})
        return [(key, criteria[key]) for key in ("true", "false")]
    if question["type"] == "choice":
        return sorted((str(key), value) for key, value in question["criteria"].items())
    return [(str(index), value) for index, value in enumerate(question["criteria"])]


@dataclass(frozen=True)
class EncodedQuestion:
    question_id: str
    question_type: int
    question_span: tuple
    option_spans: tuple
    option_ids: tuple


def encode_record(tokenizer, state, questions, max_length=16384):
    """``(input_ids, questions)`` of one text record."""

    def tokens(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    schema_ids = tokens("\n\nSCHEMA FIELDS:\n")
    encoded = []
    for index, (question_id, question) in enumerate(questions.items()):
        schema_ids.extend(tokens(f"\nFIELD {index + 1}\nID: {question_id}\nTYPE: {question['type']}\nINSTRUCTION: "))
        start = len(schema_ids)
        instructions = question.get("instructions")
        if instructions is None or instructions == "":
            instructions = str(question_id)
        schema_ids.extend(tokens(render(instructions)))
        end = len(schema_ids)
        schema_ids.extend(tokens("\nALLOWED OPTIONS:\n"))
        spans, option_ids = [], []
        for option_index, (option_id, description) in enumerate(question_options(question)):
            schema_ids.extend(tokens(f"OPTION {option_index + 1}: "))
            option_start = len(schema_ids)
            semantics = {"option_id": option_id}
            if description is not None:
                semantics["description"] = description
            schema_ids.extend(tokens(render(semantics)))
            spans.append((option_start, len(schema_ids)))
            option_ids.append(option_id)
            schema_ids.extend(tokens("\n"))
        schema_ids.extend(tokens("END FIELD\n"))
        encoded.append((str(question_id), QUESTION_TYPES[question["type"]], (start, end), spans, option_ids))
    prefix_ids = tokens(f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n")
    suffix_ids = tokens("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:")
    state_ids = tokens(render(state))
    state_ids = state_ids[: max_length - len(prefix_ids) - len(schema_ids) - len(suffix_ids)]
    offset = len(prefix_ids) + len(state_ids)
    return prefix_ids + state_ids + schema_ids + suffix_ids, [
        EncodedQuestion(
            question_id,
            kind,
            (start + offset, end + offset),
            tuple((first + offset, last + offset) for first, last in spans),
            tuple(option_ids),
        )
        for question_id, kind, (start, end), spans, option_ids in encoded
    ]


class EvidenceRoutingLayer(torch.nn.Module):
    def __init__(self, width, heads, feedforward):
        super().__init__()
        self.query_norm = torch.nn.LayerNorm(width)
        self.memory_norm = torch.nn.LayerNorm(width)
        self.attention = torch.nn.MultiheadAttention(width, heads, batch_first=True)
        self.feedforward_norm = torch.nn.LayerNorm(width)
        self.feedforward = torch.nn.Sequential(
            torch.nn.Linear(width, feedforward),
            torch.nn.GELU(),
            torch.nn.Dropout(0.0),
            torch.nn.Linear(feedforward, width),
            torch.nn.Dropout(0.0),
        )

    def forward(self, queries, memory):
        routed, _ = self.attention(
            self.query_norm(queries), self.memory_norm(memory), self.memory_norm(memory), need_weights=False
        )
        queries = queries + routed
        return queries + self.feedforward(self.feedforward_norm(queries))


class JointSchemaHead(torch.nn.Module):
    def __init__(self, hidden_size, width, routing_layers, layers, heads, feedforward):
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
            torch.nn.Linear(width * 4, width), torch.nn.GELU(), torch.nn.Dropout(0.0), torch.nn.Linear(width, 1)
        )
        self.prior_logit_scale = torch.nn.Parameter(torch.zeros(()))
        self.joint_logit_scale = torch.nn.Parameter(torch.zeros(()))
        self.residual_gate = torch.nn.Parameter(torch.zeros(()))

    def forward(self, hidden, input_ids, questions, output_embeddings):
        """One logit tensor per question of one record, from its ``[T, H]`` final hidden states."""
        hidden = self.hidden_norm(hidden)
        memory = self.memory_projection(hidden).unsqueeze(0)
        last = hidden[-1]
        means = torch.stack([hidden[slice(*question.question_span)].mean(dim=0) for question in questions])
        kinds = torch.tensor([question.question_type for question in questions], device=hidden.device)
        queries, lexicals, counts = [], [], []
        for index, question in enumerate(questions):
            contexts = torch.stack([hidden[start:end].mean(dim=0) for start, end in question.option_spans])
            lexical = torch.stack(
                [output_embeddings[input_ids[start:end]].mean(dim=0) for start, end in question.option_spans]
            )
            queries.append(
                self.option_context_projection(contexts)
                + self.option_lexical_projection(lexical)
                + self.option_question_projection(means[index]).unsqueeze(0)
            )
            lexicals.append(lexical)
            counts.append(len(question.option_spans))
        routed = torch.cat(queries, dim=0).unsqueeze(0)
        for layer in self.evidence_layers:
            routed = layer(routed, memory)
        split = list(torch.split(routed[0], counts, dim=0))
        base = self.question_projection(means)
        summaries = []
        for field, options in zip(base, split, strict=True):
            weights = torch.softmax(torch.matmul(options, field) / math.sqrt(options.shape[-1]), dim=0)
            summaries.append(torch.sum(weights.unsqueeze(-1) * options, dim=0))
        fields = (
            base
            + self.option_summary_norm(torch.stack(summaries))
            + self.global_projection(last).unsqueeze(0)
            + self.type_embedding(kinds)
        ).unsqueeze(0)
        for layer in self.layers:
            fields = layer(fields, memory)
        fields = self.field_norm(fields[0])
        logits = []
        for index, (field, lexical, options) in enumerate(zip(fields, lexicals, split, strict=True)):
            anchor = F.normalize(means[index] + last, dim=-1)
            prior = self.prior_logit_scale.clamp(max=math.log(100.0)).exp() * torch.matmul(
                F.normalize(lexical, dim=-1), anchor
            )
            options = self.option_norm(options)
            repeated = field.unsqueeze(0).expand_as(options)
            features = torch.cat([repeated, options, repeated * options, torch.abs(repeated - options)], dim=-1)
            joint = self.joint_logit_scale.clamp(max=math.log(100.0)).exp() * F.cosine_similarity(
                repeated, options, dim=-1
            ) + self.residual_scorer(features).squeeze(-1)
            logits.append(prior + torch.sigmoid(self.residual_gate) * joint)
        return logits
