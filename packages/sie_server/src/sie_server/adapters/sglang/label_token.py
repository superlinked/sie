r"""One-pass label-token decisions: a fine-tuned head scores every policy from one forward.

The checkpoint is a causal LM trained so that the next-token logits of K label tokens
after a fixed prompt (for example ``Message: {text}\nLabel:``) score K policies, usually
with an extra ``none`` label. One SGLang ``/generate`` call with ``max_new_tokens: 1``
and ``token_ids_logprob`` returns every label's log-probability, so an item costs one
forward whatever the number of questions.

Model YAML (``adapter_options.loadtime``):

- ``prompt_template``: the prompt, with exactly one ``{text}`` slot;
- ``labels``: question name to label token, each one token after the prompt;
- ``none_label``: optional label token of the "no policy applies" class;
- ``scoring``: ``softmax`` (default) normalizes over every label, ``none_label`` included;
  ``sigmoid`` scores each label against ``none_label`` alone, ``sigmoid(l_k - l_none)``.
  The engine returns log-probabilities, not raw logits, so a label's margin is taken
  against the other labels (softmax) or against ``none_label`` (sigmoid);
- ``calibration``: optional ``{name: {scale, bias}}``; a label's probability becomes
  ``sigmoid(scale * z + bias)``, where ``z`` is the log-odds of its uncalibrated probability.

A question is a predicate whose ``name`` selects a label (on ``/v1/systemone`` the question
id is the name when ``name`` is absent). Instructions are not read: the policy is in the
weights.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from sie_server.adapters.decision.base import Row
from sie_server.adapters.decision.questions import Question, content_text
from sie_server.adapters.sglang.decision import SGLangDecisionAdapter
from sie_server.types.inputs import InvalidInputError, Item

MAX_LABELS = 255
_SCORING = ("softmax", "sigmoid")
_TEXT = "{text}"


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def _logsumexp(values: list[float]) -> float:
    if not values:
        return -math.inf
    peak = max(values)
    return peak + math.log(math.fsum(math.exp(value - peak) for value in values))


class SGLangLabelTokenAdapter(SGLangDecisionAdapter):
    """Score every named label of a fine-tuned classification head in one engine forward."""

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        prompt_template: str,
        labels: dict[str, str],
        none_label: str | None = None,
        scoring: str = "softmax",
        calibration: dict[str, dict[str, float]] | None = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(prompt_template, str) or prompt_template.count(_TEXT) != 1:
            raise ValueError("prompt_template must contain exactly one {text} slot")
        if (
            not isinstance(labels, dict)
            or not 1 <= len(labels) <= MAX_LABELS
            or any(not isinstance(name, str) or not name for name in labels)
            or any(not isinstance(token, str) or not token for token in labels.values())
        ):
            raise ValueError(f"labels must map 1 to {MAX_LABELS} question names to nonempty label tokens")
        if none_label is not None and (not isinstance(none_label, str) or not none_label):
            raise ValueError("none_label must be a nonempty label token")
        tokens = [*labels.values(), *([] if none_label is None else [none_label])]
        if len(set(tokens)) != len(tokens):
            raise ValueError("Every label, none_label included, needs its own label token")
        if scoring not in _SCORING:
            raise ValueError("scoring must be softmax or sigmoid")
        if scoring == "sigmoid" and none_label is None:
            raise ValueError("sigmoid scoring compares each label with none_label, which is required")
        if scoring == "softmax" and len(tokens) < 2:
            raise ValueError("softmax scoring needs at least two label tokens, none_label included")
        calibration = {} if calibration is None else calibration
        if not isinstance(calibration, dict) or set(calibration) - set(labels):
            raise ValueError("calibration must map configured label names to {scale, bias}")
        for name, entry in calibration.items():
            if (
                not isinstance(entry, dict)
                or set(entry) - {"scale", "bias"}
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in entry.values())
                or entry.get("scale", 1.0) <= 0
            ):
                raise ValueError(f"calibration for {name!r} needs a positive finite scale and a finite bias")
        if "temperatures" in kwargs or "structured_noul" in kwargs:
            raise ValueError("Label-token decisions do not take KnowLine temperatures or structured_noul")
        super().__init__(model_name_or_path, **kwargs)
        self._prompt_template = prompt_template
        self._label_names = tuple(labels)
        self._label_tokens_text = tuple(tokens)
        self._scoring = scoring
        self._calibration = {
            name: (float(entry.get("scale", 1.0)), float(entry.get("bias", 0.0))) for name, entry in calibration.items()
        }

    def extract_items_share_batches(self) -> bool:
        """An ``extract`` batch is one engine forward of short rows that answers every item at once."""
        return True

    def _label_tokens(self, tokenizer: Any) -> tuple[tuple[str, ...], tuple[int, ...]]:
        """Each label must be exactly one token right after the rendered prompt."""
        context = self._prompt_template.replace(_TEXT, "x")
        base = tokenizer.encode(context, add_special_tokens=False)
        ids: list[int] = []
        for token in self._label_tokens_text:
            full = tokenizer.encode(context + token, add_special_tokens=False)
            if len(full) != len(base) + 1 or full[: len(base)] != base:
                raise ValueError(f"Label token {token!r} is not one token after the prompt template")
            ids.append(full[-1])
        if len(set(ids)) != len(ids):
            raise ValueError("Label tokens must have distinct token ids")
        return self._label_tokens_text, tuple(ids)

    def _parse_questions(self, schema: dict[str, Any] | None) -> tuple[Question, ...]:
        if not isinstance(schema, Mapping) or not 1 <= len(schema) <= MAX_LABELS:
            raise InvalidInputError(f"Decisions require 1 to {MAX_LABELS} questions")
        questions: list[Question] = []
        for qid, definition in schema.items():
            if not isinstance(qid, str) or not qid or not isinstance(definition, Mapping):
                raise InvalidInputError("Decision questions need nonempty string IDs and object definitions")
            if set(definition) - {"type", "name", "instructions", "criteria"}:
                raise InvalidInputError("Decision questions accept only type, name, instructions and criteria")
            if definition.get("type") != "noul" or definition.get("criteria") is not None:
                raise InvalidInputError("This model answers predicate questions only")
            name = definition.get("name", qid)
            if not isinstance(name, str) or name not in self._label_names:
                raise InvalidInputError(
                    f"Unknown question name {name!r}; the model's names are {list(self._label_names)}"
                )
            questions.append(Question(qid, "noul", "", ("false", "true"), ("", ""), (), {**definition, "name": name}))
        return tuple(questions)

    def _item_rows(self, index: int, item: Item, questions: tuple[Question, ...]) -> list[Row]:
        state = self._raw_state(item)
        if not isinstance(state, str):
            raise InvalidInputError("This model reads one text, not messages or a JSON state")
        with self._tokenizer_guard():
            prompt = self._prompt_template.replace(_TEXT, content_text(self._tokenizer, state))
            ids = self._tokenizer.encode(prompt, add_special_tokens=False)
        if not ids:
            raise InvalidInputError("The rendered decision prompt is empty")
        return [Row(index, questions, {"input_ids": torch.tensor(ids, dtype=torch.long)})]

    def label_probabilities(self, logprobs: list[float]) -> dict[str, float]:
        """Each label's probability from the label tokens' log-probabilities, in configuration order."""
        probabilities: dict[str, float] = {}
        for index, name in enumerate(self._label_names):
            if self._scoring == "sigmoid":
                reference = logprobs[-1]
            else:
                reference = _logsumexp([value for other, value in enumerate(logprobs) if other != index])
            margin = logprobs[index] - reference
            scale, bias = self._calibration.get(name, (1.0, 0.0))
            probabilities[name] = _sigmoid(scale * margin + bias)
        return probabilities

    def _forward(self, rows: list[Row]) -> list[list[float]]:
        ids = [list(self._code_ids) for _ in rows]
        distributions: list[list[float]] = []
        for row, logprobs in zip(rows, self._label_logprobs(rows, ids), strict=True):
            probabilities = self.label_probabilities(logprobs)
            for question in row.questions:
                probability = probabilities[question.source["name"]]
                distributions.append([1.0 - probability, probability])
        return distributions
