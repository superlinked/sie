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
  ``sigmoid(scale * z + bias)``, where ``z`` is the log-odds of its uncalibrated probability;
- ``max_concurrent_dispatch``: ``extract`` batches the worker may have in flight at once
  (default 64; SGLang's ``--max-running-requests`` bounds what the engine runs together).

Values refitted on every retrain live with the weights, in the checkpoint's
``decision_config.json`` (``format_id: label-token-scoring-v1``):

- ``version``: the id of these weights, returned with every answer;
- ``calibration``: as above; it replaces the YAML's, which must then be absent;
- ``segments``: optional ``{segment: [label names]}``. A model with segments needs one per
  input (``item.metadata.segment``); a label outside the input's segment is answered
  ``not_applicable`` and left out of the softmax.

A question is a predicate whose ``name`` selects a label (on ``/v1/systemone`` the question
id is the name when ``name`` is absent). Instructions are not read: the policy is in the
weights. Rows are 10 to a few hundred tokens, so a forward is bounded by
``max_forward_tokens`` alone and an ``extract`` batch is usually one engine call.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar

import torch

from sie_server.adapters.decision.base import Row
from sie_server.adapters.decision.questions import Question, content_text
from sie_server.adapters.sglang.decision import SGLangDecisionAdapter, _split_lora
from sie_server.core.inference_output import ExtractOutput
from sie_server.types.inputs import InvalidInputError, Item

MAX_LABELS = 255
MAX_WARMUP_ROWS = 128
# Rounds of overlapping engine calls at the end of warm-up, the largest batch each sends,
# and how many sample lengths (one to this many words) their rows mix.
WARMUP_OVERLAP_ROUNDS = 3
WARMUP_OVERLAP_ROWS = 4
WARMUP_OVERLAP_LENGTHS = 16
# A request names its segment in at most this many characters.
MAX_SEGMENT_CHARS = 128
# A refused input repeats its message and the version in one answer per question, up to
# the request's answer bound, inside one bounded native reply: both are bounded in
# JSON-encoded bytes, the message here and the version by its printable-ASCII form.
MAX_REFUSAL_BYTES = 160
_VERSION = re.compile(r"[ -!#-\[\]-~]{1,128}")
_LISTED_SEGMENTS = 8
SCORING_CONFIG = "decision_config.json"
SCORING_FORMAT = "label-token-scoring-v1"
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


def _json_bytes(text: str) -> int:
    return len(json.dumps(text))


def _valid_unicode(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _bounded(message: str) -> str:
    """``message`` cut to at most ``MAX_REFUSAL_BYTES`` once JSON-encoded, escapes and all."""
    if _json_bytes(message) <= MAX_REFUSAL_BYTES:
        return message
    kept, size = [], _json_bytes("...")
    for char in message:
        size += _json_bytes(char) - 2
        if size > MAX_REFUSAL_BYTES:
            break
        kept.append(char)
    return "".join(kept) + "..."


def _calibration(value: Any, labels: tuple[str, ...]) -> dict[str, tuple[float, float]]:
    if not isinstance(value, dict) or set(value) - set(labels):
        raise ValueError("calibration must map configured label names to {scale, bias}")
    for name, entry in value.items():
        if (
            not isinstance(entry, dict)
            or set(entry) - {"scale", "bias"}
            or any(type(number) not in (int, float) or not math.isfinite(number) for number in entry.values())
            or entry.get("scale", 1.0) <= 0
        ):
            raise ValueError(f"calibration for {name!r} needs a positive finite scale and a finite bias")
    return {name: (float(entry.get("scale", 1.0)), float(entry.get("bias", 0.0))) for name, entry in value.items()}


class SGLangLabelTokenAdapter(SGLangDecisionAdapter):
    """Score every named label of a fine-tuned classification head in one engine forward."""

    max_forward_rows = None
    padded_forward = False
    _checkpoint_files: ClassVar[tuple[str, ...]] = (SCORING_CONFIG,)

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        prompt_template: str,
        labels: dict[str, str],
        none_label: str | None = None,
        scoring: str = "softmax",
        calibration: dict[str, dict[str, float]] | None = None,
        max_concurrent_dispatch: int = 64,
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
        configured = _calibration({} if calibration is None else calibration, tuple(labels))
        if "temperatures" in kwargs or "structured_noul" in kwargs:
            raise ValueError("Label-token decisions do not take KnowLine temperatures or structured_noul")
        super().__init__(model_name_or_path, max_concurrent_dispatch=max_concurrent_dispatch, **kwargs)
        self._prompt_template = prompt_template
        self._label_names = tuple(labels)
        self._label_tokens_text = tuple(tokens)
        self._scoring = scoring
        self._has_none = none_label is not None
        self._yaml_calibration = calibration is not None
        self._yaml_calibration_values = configured
        self._calibration = configured
        self._version: str | None = None
        self._segments: dict[str, frozenset[str]] | None = None

    @property
    def version(self) -> str | None:
        """The version id of the loaded weights, from their scoring config."""
        return self._version

    def _configure(self, directory: Path) -> None:
        # A reload starts from the model YAML, not from the previous checkpoint's scoring config.
        self._version, self._calibration, self._segments = None, self._yaml_calibration_values, None
        path = directory / SCORING_CONFIG
        # Only an absent entry means no scoring config; a broken link is a broken checkpoint.
        if not path.exists() and not path.is_symlink():
            return
        if not path.is_file():
            raise ValueError(f"{SCORING_CONFIG} must be a file")
        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("format_id") != SCORING_FORMAT:
            raise ValueError(f"{SCORING_CONFIG} must declare format_id {SCORING_FORMAT}")
        if set(config) - {"format_id", "version", "calibration", "segments"}:
            raise ValueError(f"{SCORING_CONFIG} accepts only format_id, version, calibration and segments")
        version = config.get("version")
        if not isinstance(version, str) or not _VERSION.fullmatch(version):
            raise ValueError(
                f"{SCORING_CONFIG} needs a version id of 1 to 128 printable ASCII characters, without quotes or backslashes"
            )
        calibration = self._calibration
        if "calibration" in config:
            if self._yaml_calibration:
                raise ValueError("Calibration belongs either to the model YAML or to the checkpoint, not both")
            calibration = _calibration(config["calibration"], self._label_names)
        segments = None
        if "segments" in config:
            segments = config["segments"]
            if not isinstance(segments, dict) or not segments:
                raise ValueError("segments must map segment names to the labels that apply")
            minimum = 1 if self._has_none or self._scoring == "sigmoid" else 2
            for name, applicable in segments.items():
                if (
                    not isinstance(name, str)
                    or not 1 <= len(name) <= MAX_SEGMENT_CHARS
                    or not _valid_unicode(name)
                    or not isinstance(applicable, list)
                    or len(applicable) < minimum
                    or len(set(applicable)) != len(applicable)
                    or set(applicable) - set(self._label_names)
                ):
                    raise ValueError(
                        f"segment {name!r} must be named in 1 to {MAX_SEGMENT_CHARS} characters"
                        f" and list at least {minimum} distinct configured labels"
                    )
            segments = {name: frozenset(applicable) for name, applicable in segments.items()}
        self._version, self._calibration, self._segments = version, calibration, segments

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

    def _extract_questions(
        self,
        labels: list[str] | None,
        output_schema: dict[str, Any] | None,
        instruction: str | None,
        options: dict[str, Any] | None,
    ) -> tuple[Question, ...]:
        """Classification labels name the model's own labels: one predicate each, at its position."""
        if labels is None:
            return super()._extract_questions(labels, output_schema, instruction, options)
        if output_schema is not None:
            raise InvalidInputError("Supply either classification labels or typed output_schema questions")
        if not isinstance(labels, list) or not labels:
            raise InvalidInputError(f"Classification requires 1 to {MAX_LABELS} of the model's labels")
        rest = dict(options) if isinstance(options, dict) else options
        if isinstance(rest, dict):
            multi_label = rest.pop("multi_label", True)
            if not isinstance(multi_label, bool):
                raise InvalidInputError("multi_label must be a boolean")
            if multi_label is False and len(labels) > 1:
                raise InvalidInputError("This model scores each label on its own; it has no exclusive choice")
            if "hypothesis_template" in rest:
                raise InvalidInputError("This model scores its own labels and reads no hypothesis_template")
        named = {str(index): {"type": "noul", "name": label} for index, label in enumerate(labels)}
        return super()._extract_questions(None, named, instruction, rest)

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

    def _segment(self, item: Item) -> str | None:
        segment = (item.metadata or {}).get("segment")
        if self._segments is None:
            if segment is not None:
                raise InvalidInputError("This model has no segments; omit segment")
            return None
        if segment is None:
            raise InvalidInputError(f"This model needs a segment, one of {self._segment_names()}")
        if not isinstance(segment, str) or segment not in self._segments:
            raise InvalidInputError(
                f"Unknown segment {segment!r:.40}; the model's segments are {self._segment_names()}"
            )
        return segment

    def _refuses_segment(self, item: Item) -> bool:
        try:
            self._segment(item)
        except InvalidInputError:
            return True
        return False

    def _segment_names(self) -> str:
        names = sorted(self._segments or ())
        listed = ", ".join(repr(name) for name in names[:_LISTED_SEGMENTS])
        return f"[{listed}, ... {len(names)} in all]" if len(names) > _LISTED_SEGMENTS else f"[{listed}]"

    def _item_rows(self, index: int, item: Item, questions: tuple[Question, ...]) -> list[Row]:
        segment = self._segment(item)
        state = self._raw_state(item)
        if not isinstance(state, str):
            raise InvalidInputError("This model reads one text, not messages or a JSON state")
        return [self._row(index, state, questions, segment)]

    def _row(self, index: int, state: str, questions: tuple[Question, ...], segment: str | None) -> Row:
        with self._tokenizer_guard():
            prompt = self._prompt_template.replace(_TEXT, content_text(self._tokenizer, state))
            # A fast tokenizer reports text it cannot convert as an unrelated TypeError, so the
            # input is checked first and only this fault becomes the input's refusal.
            if not _valid_unicode(prompt):
                raise InvalidInputError("The input is not valid Unicode text")
            ids = self._tokenizer.encode(prompt, add_special_tokens=False)
        if not ids:
            raise InvalidInputError("The rendered decision prompt is empty")
        return Row(index, questions, {"input_ids": torch.tensor(ids, dtype=torch.long)}, segment=segment)

    def label_probabilities(self, logprobs: list[float], segment: str | None = None) -> dict[str, float]:
        """The probability of each label that applies in ``segment``, from the label tokens' log-probabilities.

        A label outside the segment is left out, of the result and of the softmax.
        """
        applicable = [
            index
            for index, name in enumerate(self._label_names)
            if self._segments is None or segment is None or name in self._segments[segment]
        ]
        scored = [*applicable, *([len(self._label_names)] if self._has_none else [])]
        probabilities: dict[str, float] = {}
        for index in applicable:
            name = self._label_names[index]
            if self._scoring == "sigmoid":
                reference = logprobs[-1]
            else:
                reference = _logsumexp([logprobs[other] for other in scored if other != index])
            margin = logprobs[index] - reference
            scale, bias = self._calibration.get(name, (1.0, 0.0))
            probabilities[name] = _sigmoid(scale * margin + bias)
        return probabilities

    def _forward(self, rows: list[Row]) -> list[list[float]]:
        ids = [list(self._code_ids) for _ in rows]
        distributions: list[list[float]] = []
        for row, logprobs in zip(rows, self._label_logprobs(rows, ids), strict=True):
            probabilities = self.label_probabilities(logprobs, row.segment)
            for question in row.questions:
                probability = probabilities.get(question.source["name"])
                distributions.append([] if probability is None else [1.0 - probability, probability])
        return distributions

    def _answer(self, question: Question, probabilities: list[float]) -> dict[str, Any]:
        result = {"type": "not_applicable"} if not probabilities else super()._answer(question, probabilities)
        if self._version is not None:
            result["version"] = self._version
        return result

    def extract(self, items: list[Item], **kwargs: Any) -> ExtractOutput:
        """Answer every item; an item the model cannot read keeps its ``error`` and is answered ``input_error``.

        The answers, one per question, carry what the item error cannot: the version of the weights
        and ``param: segment`` for a refusal of the item's segment rather than its text.
        """
        output = super().extract(items, **kwargs)
        if output.data is None or output.errors is None or all(error is None for error in output.errors):
            return output
        questions = self._extract_questions(
            kwargs.get("labels"),
            kwargs.get("output_schema"),
            kwargs.get("instruction"),
            _split_lora(kwargs.get("options"))[1],
        )
        for index, error in enumerate(output.errors):
            if error is not None:
                answer = {"type": "input_error", "code": error.code, "message": _bounded(error.message)}
                if self._refuses_segment(items[index]):
                    answer["param"] = "segment"
                if self._version is not None:
                    answer["version"] = self._version
                output.data[index] = {question.id: dict(answer) for question in questions}
        return output

    def warmup(self) -> None:
        """Score batches of every size up to the largest one forward takes, before the worker is ready.

        A new engine serves its first batches of each size slowly; this pays that cost here.
        When the worker dispatches more than one batch at a time, the engine also compiles
        kernels the first time a call arrives while another is running, and again for each
        new way its rows line up in memory, so warm-up ends with rounds of
        ``max_concurrent_dispatch()`` calls sent at once, of rows with varied lengths.
        The sample is the shorter of two that fit ``max_seq_length`` and ``max_forward_tokens``;
        when neither fits, nothing is sent.
        """
        self._check_decision_loaded()
        question = self._parse_questions({self._label_names[0]: {"type": "noul"}})
        segment = None if self._segments is None else next(iter(self._segments))
        limit = min(self._max_seq_length, self._max_forward_tokens)
        fitting = []
        for text in ("warm up", "x"):
            try:
                row = self._row(0, text, question, segment)
            except InvalidInputError:
                continue
            if row.length <= limit:
                fitting.append(row)
        row = min(fitting, key=lambda row: row.length, default=None)
        if row is None:
            return
        largest = min(MAX_WARMUP_ROWS, self._max_forward_tokens // row.length)
        for size in range(1, largest + 1):
            self._forward([row] * size)
        width = self.max_concurrent_dispatch()
        if width > 1:
            varied = {row.length: row}
            for words in range(2, WARMUP_OVERLAP_LENGTHS + 1):
                try:
                    sample = self._row(0, " ".join(["x"] * words), question, segment)
                except InvalidInputError:
                    continue
                if sample.length <= limit:
                    varied.setdefault(sample.length, sample)
            samples = list(varied.values())
            batches = []
            for index in range(width):
                batch, tokens = [], 0
                for offset in range(1 + index % WARMUP_OVERLAP_ROWS):
                    sample = samples[(index + offset) % len(samples)]
                    if batch and tokens + sample.length > self._max_forward_tokens:
                        break
                    batch.append(sample)
                    tokens += sample.length
                batches.append(batch)
            with ThreadPoolExecutor(max_workers=width, thread_name_prefix="label-token-warmup") as pool:
                for _ in range(WARMUP_OVERLAP_ROUNDS):
                    list(pool.map(self._forward, batches))
