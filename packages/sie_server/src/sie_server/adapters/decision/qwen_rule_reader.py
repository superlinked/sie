r"""One-pass label-token decisions that read each question's rule from the prompt.

The in-process label-token engine (``qwen_label_token``) for a checkpoint or adapter trained to follow a rule written in
the prompt. Its questions are open: ``/v1/decisions`` and ``/v1/systemone`` send a predicate's ``instructions``, which
fill the template's ``{instructions}`` slot. Each question about an item is one row, and rows of every item, question
and LoRA share forwards.

Model YAML (``adapter_options.loadtime``): as for ``QwenLabelTokenAdapter``, with these differences:

- ``prompt_template`` holds ``{instructions}`` and ``{text}`` once each, for example
  ``Rule: {instructions}\nMessage: {text}\nAnswer:``;
- ``labels`` names one label, whose token means that the rule applies, and ``none_label`` is the token that means it
  does not. The answer is the first one's probability against the second;
- ``max_prompt_tokens`` is refused: a cut rule or text would be answered as if it had been read. An item with a prompt
  longer than ``max_seq_length`` is refused with ``INPUT_TOO_LONG``;
- a ``decision_config.json`` may hold ``version``, ``scoring`` and ``calibration``, not ``segments``.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import torch

from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters.decision.base import MAX_ITEM_TOKENS
from sie_server.adapters.decision.label_scoring import item_segment, valid_unicode
from sie_server.adapters.decision.questions import Question, parse_questions
from sie_server.adapters.decision.qwen_label_token import (
    _INSTRUCTIONS,
    _TEXT,
    LabelConfig,
    QwenLabelTokenAdapter,
    _Call,
    _Scoring,
)
from sie_server.adapters.errors import InputTooLongError
from sie_server.core.inference_output import ExtractItemError, ExtractOutput
from sie_server.types.inputs import InvalidInputError, Item
from sie_server.types.responses import ErrorCode


class RuleConfig(LabelConfig):
    """A label-token prompt with a slot for the question's rule, answered by one label or ``none_label``."""

    slots: ClassVar[tuple[str, ...]] = (_INSTRUCTIONS, _TEXT)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if len(self.names) != 1 or not self.has_none:
            raise ValueError("A model that reads rules needs exactly one label and a none_label")
        # Values are neutralized one by one; joined directly, two of them could spell a special token.
        if any(first + second in self.prompt_template for first, second in itertools.permutations(self.slots, 2)):
            raise ValueError("prompt_template needs text between {instructions} and {text}")

    def parse_questions(self, schema: Mapping[str, Any] | None) -> tuple[Question, ...]:
        questions = parse_questions(schema)
        for question in questions:
            if question.kind != "noul" or question.source.get("criteria") is not None:
                raise InvalidInputError("This model answers predicate questions only")
            if not question.source.get("instructions") or not question.instructions.strip():
                raise InvalidInputError("This model reads its rule from the question; instructions must not be empty")
            if not valid_unicode(question.instructions):
                raise InvalidInputError("Question instructions are not valid Unicode text")
        return questions


class QwenRuleReaderAdapter(QwenLabelTokenAdapter):
    """Answer open predicate questions with a Qwen3.5 checkpoint trained to read a rule from its prompt."""

    spec: ClassVar[AdapterSpec] = replace(QwenLabelTokenAdapter.spec, surfaces=("decisions",))
    label_config: ClassVar[type[LabelConfig]] = RuleConfig

    cuts_prompts: ClassVar[bool] = False

    def _extract_questions(
        self,
        labels: list[str] | None,
        output_schema: dict[str, Any] | None,
        instruction: str | None,
        options: dict[str, Any] | None,
    ) -> tuple[Question, ...]:
        if labels is not None:
            raise InvalidInputError("This model answers questions with their own instructions, not labels")
        return super()._extract_questions(None, output_schema, instruction, options)

    def _read_scoring(self, directory: Path) -> _Scoring:
        scoring = super()._read_scoring(directory)
        if scoring.segments is not None:
            raise ValueError("decision_config.json: a model that reads rules has no segments")
        return scoring

    def extract_item_costs(
        self, items: list[Item], *, output_schema: dict[str, Any] | None = None, **kwargs: Any
    ) -> list[int] | None:
        """Prompt tokens per item, over all its questions; fills the token cache as the parent's hook does."""
        if self._engine is None or self._tokenizer is None:
            return super().extract_item_costs(items, output_schema=output_schema, **kwargs)
        try:
            questions = self._config.parse_questions(output_schema)
        except (InvalidInputError, InputTooLongError):
            return None
        costs, order = [], self._longest_rule_first(questions)
        for item in items:
            try:
                costs.append(sum(map(len, self._question_rows(item, questions, order))))
            except (InvalidInputError, InputTooLongError):
                costs.append(MAX_ITEM_TOKENS * 4)
        return costs

    def _longest_rule_first(self, questions: tuple[Question, ...]) -> list[int] | None:
        """Question positions by the length of their prompts without a text, or None if one does not fit even then."""
        sizes = [len(ids) for ids in self._encode([self._render("", question.instructions) for question in questions])]
        if max(sizes) > self._max_seq_length:
            return None
        return sorted(range(len(sizes)), key=lambda i: -sizes[i])

    def _question_rows(self, item: Item, questions: tuple[Question, ...], order: list[int] | None) -> list[list[int]]:
        """One row of token ids per question.

        Prompts are tokenized in ``order`` (``_longest_rule_first``) up to the first that does not fit, so a refused
        text is read about once and not once per question, and a rule that never fits is not read again per item.

        Raises:
            InputTooLongError: A prompt exceeds ``max_seq_length``, or the item's prompts together the item budget.
            InvalidInputError: The item is not one text.
        """
        item_segment(item, None)
        state = self._raw_state(item)
        if order is None:
            raise InputTooLongError(
                f"A question's instructions do not fit the {self._max_seq_length} tokens the model reads."
                " No input was truncated"
            )
        rows: list[list[int]] = [[] for _ in questions]
        used = 0
        for position in order:
            [ids] = self._encode([self._render(state, questions[position].instructions)])
            if len(ids) > self._max_seq_length:
                raise InputTooLongError(
                    f"The rule and the text need {len(ids)} tokens; the model reads at most {self._max_seq_length}."
                    " No input was truncated"
                )
            used += len(ids)
            if used > MAX_ITEM_TOKENS:
                raise InputTooLongError("Decision rows exceed the token budget; no input was truncated")
            rows[position] = ids
        return rows

    def _plan(
        self,
        items: list[Item],
        labels: list[str] | None,
        output_schema: dict[str, Any] | None,
        instruction: str | None,
        options: dict[str, Any] | None,
        slot: int | None,
        scoring: _Scoring,
    ) -> _Call:
        self._check_decision_loaded()
        call = _Call(
            self._extract_questions(labels, output_schema, instruction, options), len(items), None, None, scoring
        )
        order = self._longest_rule_first(call.questions)
        for index, item in enumerate(items):
            try:
                rows = self._question_rows(item, call.questions, order)
            except InputTooLongError as exc:
                call.errors[index] = ExtractItemError(code=ErrorCode.INPUT_TOO_LONG.value, message=str(exc))
            except InvalidInputError as exc:
                call.errors[index] = ExtractItemError(code=ErrorCode.INVALID_INPUT.value, message=str(exc))
            else:
                call.rows.extend(rows)
                call.owners.extend([index] * len(rows))
        return call

    def _answer_call(self, call: _Call, logits: torch.Tensor | None) -> ExtractOutput:
        data: list[dict[str, Any]] = [{} for _ in range(call.items)]
        counts = [0] * call.items
        if call.rows and logits is not None:
            scoring = call.scoring
            probabilities = self._config.probabilities(logits, None, scoring.calibration, scoring.mode)
            if not bool(torch.isfinite(probabilities).all()):
                raise ValueError("Decision model returned an invalid probability distribution")
            version = {} if scoring.version is None else {"version": scoring.version}
            answered = zip(call.owners, call.rows, probabilities[:, 0].cpu().tolist(), strict=True)
            for position, (index, ids, p) in enumerate(answered):
                question = call.questions[position % len(call.questions)]
                counts[index] += len(ids)
                data[index][question.id] = {
                    "type": "noul",
                    "noul": p,
                    "answer": p > 0.5,
                    "confidence": max(p, 1.0 - p),
                    **version,
                }
        return ExtractOutput(
            entities=[[] for _ in range(call.items)],
            data=data,
            errors=list(call.errors),
            input_token_counts=counts,
        )
