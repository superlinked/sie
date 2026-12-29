r"""One-pass label-token decisions on a native Qwen3.5 checkpoint, run in process.

The same model contract as the SGLang lane's label-token adapter: a causal LM fine-tuned so that the logits of K
label tokens after a fixed prompt (for example ``Message: {text}\nLabel:``) score K policies, usually with an extra
``none`` label. Every question about an item is answered from one forward of ``_qwen3_5_fast``.

Model YAML (``adapter_options.loadtime``): ``prompt_template``, ``labels``, ``none_label``, ``scoring`` and
``calibration`` as on the SGLang lane, plus:

- ``linear``: ``bf16``, or ``fp8_triton`` (FP8 weights and activations with per-channel and per-token scales). A device
  without CUDA runs eager bf16 forwards whatever ``linear`` and ``graph_tokens`` say;
- ``max_prompt_tokens``: cut a longer rendered prompt to this many tokens by dropping the end of the text, keeping
  the template after ``{text}`` so the label cue stays last; unset, a longer prompt than ``max_seq_length`` is an
  error. With it set, an item's text is read up to 64 characters per allowed
  token before tokenizing, which bounds tokenizer work on very long inputs;
- ``clean_text``: put an input's text into plain letters before tokenizing (see ``text_cleanup``); off by default, because
  it changes what the model reads;
- ``reuse_prefix``: run the prompt's leading tokens shared by every message once at load and start every row from
  their state (exact);
- ``graph_tokens``: token buckets of at most ``max_forward_tokens`` with one CUDA graph each, rows packed exactly; a
  forward is capped at the largest bucket and replays the smallest that fits (for example 128 to 2,048 by 128); empty
  runs eager forwards, whose kernel launches hold the GIL;
- ``allow_eager_rows``: let a row longer than the largest bucket run eagerly. By default the load fails when the
  longest row the model accepts, less the shared prefix, does not fit that bucket;
- ``max_forward_tokens``: tokens per forward;
- ``lora_paths`` (with ``lora_revisions``, ``max_loaded_loras`` up to 256 and ``lora_rank``): declared PEFT adapters
  of that rank that a request selects with its LoRA option. Each resident adapter has a slot
  that loading writes in place while the model serves, so the recorded graphs serve it without being recorded again;
  rows of different adapters share one forward, each with the result it has alone in a forward of the same size. A
  ``head.pt`` with its ``label_tokens.json`` (the order of its rows), fetched with the adapter weights at their
  revision, replaces the label rows for that adapter. ``label_tokens.json`` may also list
  ``active_label_token_ids``, the label tokens the adapter scores (``none_label``'s included): the others are left
  out of its rows' softmax and score 0. The model allocates
  every slot on the device when it loads, so its memory grows with ``max_loaded_loras``: each slot holds an adapter's
  projections, its label rows and its state for the shared prompt prefix (about 90 MB at rank 8 on Qwen3.5-9B);
- ``preload_loras``: names in ``lora_paths`` that are resident, and never evicted, from the moment the model is
  loaded. The load fails if one of them cannot be loaded. Unset, every adapter loads on its first request.

Values refitted on every retrain live with the weights, in a ``decision_config.json`` as on the SGLang lane (``version``,
``scoring``, ``calibration``, ``segments``; see ``label_scoring``). It describes only the weights of its own directory: the base
checkpoint's applies to rows without a LoRA, and an adapter's, fetched with its weights and published with its slot, to
that adapter's rows. An adapter without one inherits nothing from the base checkpoint: its answers have no ``version``,
it has no segments, and the model YAML's scoring and calibration apply.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import math
import re
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import torch

from sie_server.adapters._checkpoint import resolve_checkpoint
from sie_server.adapters._lora_source import resolve_lora_source
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ERR_NOT_LOADED
from sie_server.adapters.decision.base import MAX_ITEM_TOKENS, DecisionBatchAdapter, row_too_long
from sie_server.adapters.decision.classification import classifications
from sie_server.adapters.decision.label_scoring import (
    SCORING_CONFIG,
    ScoringConfig,
    check_scoring,
    input_error_answer,
    item_segment,
    minimum_segment_labels,
    read_scoring_config,
    valid_unicode,
)
from sie_server.adapters.decision.questions import Question, neutralize, spelled_across
from sie_server.adapters.decision.text_cleanup import clean_text as in_plain_letters
from sie_server.adapters.errors import InputTooLongError
from sie_server.adapters.lora import LoraRuntimeConfig, LoraUnavailableError
from sie_server.adapters.sglang._lora import validate_preload_loras
from sie_server.config.model import is_immutable_revision
from sie_server.core.inference_output import ExtractItemError, ExtractOutput
from sie_server.types.inputs import InvalidInputError, Item
from sie_server.types.lora import InvalidLoraSelectionError, split_lora_selection
from sie_server.types.responses import ErrorCode

logger = logging.getLogger(__name__)

MAX_LABELS = 255
CALIBRATION_MIN_SCALE = 1e-3
CALIBRATION_LIMIT = 1e3
# The LoRA kernels address a slot's weights with 32-bit offsets; 256 slots keep every Qwen3.5 dense projection's pool
# in range up to lora_rank 64.
MAX_LORA_SLOTS = 256
_TEXT = "{text}"
_INSTRUCTIONS = "{instructions}"
_FILES = (
    "config.json",
    "model*.safetensors",
    "model*.safetensors.index.json",
    "tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template*",
    SCORING_CONFIG,
)
# Bytes of rendered prompts and their token ids that the tokenization cache keeps.
_ID_CACHE_BYTES = 64 * 2**20
_CHARS_PER_TOKEN_BOUND = 64
# An adapter's own label rows, fetched with its weights at the same revision.
_HEAD_FILES = ("head.pt", "label_tokens.json")
_ADAPTER_FILES = (*_HEAD_FILES, SCORING_CONFIG)
# Primed outputs kept for the worker's per-configuration calls; a missed one is dropped.
_MAX_PRIMED = 256
_NONE_SCORED = "This adapter scores none of the requested labels"
# The first GPU generation with FP8 kernels in Triton (Ada).
_FP8_CAPABILITY = (8, 9)
# Seconds an eviction waits for the calls that hold the adapter.
_DRAIN_S = 30.0


def _cached_bytes(prompt: str, ids: list[int]) -> int:
    return sys.getsizeof(prompt) + sys.getsizeof(ids) + sum(map(sys.getsizeof, ids))


def _reserved(device: str | None) -> int:
    """Device memory this process holds; 0 on the CPU, whose weights are host memory."""
    if str(device).startswith("cuda"):
        return torch.cuda.memory_reserved(device)
    return torch.mps.driver_allocated_memory() if str(device).startswith("mps") else 0


def _logsumexp_of_others(logits: torch.Tensor) -> torch.Tensor:
    """``[rows, n]``: for each column, the log-sum-exp of the row's other columns.

    The row's largest term stays in every other column's sum, so subtracting a column's own share does not cancel;
    the largest column's own value is computed with that column left out.
    """
    peak = logits.max(-1, keepdim=True).values
    weights = (logits - peak).exp()
    others = peak + (weights.sum(-1, keepdim=True) - weights).log()
    top = logits.argmax(-1, keepdim=True)
    return others.scatter(-1, top, torch.logsumexp(logits.scatter(-1, top, float("-inf")), -1, keepdim=True))


class Calibration:
    """Each label's ``sigmoid(scale * z + bias)``, in the order of ``names``."""

    def __init__(self, names: Sequence[str], calibration: Mapping[str, Mapping[str, float]]) -> None:
        if set(calibration) - set(names):
            raise ValueError("calibration must map configured label names to {scale, bias}")
        for name, entry in calibration.items():
            if (
                not isinstance(entry, Mapping)
                or set(entry) - {"scale", "bias"}
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in entry.values())
                or not CALIBRATION_MIN_SCALE <= entry.get("scale", 1.0) <= CALIBRATION_LIMIT
                or not abs(entry.get("bias", 0.0)) <= CALIBRATION_LIMIT
            ):
                raise ValueError(
                    f"calibration for {name!r} needs a scale in [{CALIBRATION_MIN_SCALE}, {CALIBRATION_LIMIT}] and a "
                    f"bias in [-{CALIBRATION_LIMIT}, {CALIBRATION_LIMIT}]"
                )
        scales = [float(calibration.get(n, {}).get("scale", 1.0)) for n in names]
        biases = [float(calibration.get(n, {}).get("bias", 0.0)) for n in names]
        self.scale = torch.tensor(scales, dtype=torch.float32)
        self.bias = torch.tensor(biases, dtype=torch.float32)
        lost = (self.bias == 0) & (torch.tensor(biases, dtype=torch.float64) != 0)
        if not bool(
            torch.isfinite(self.scale).all()
            and (self.scale > 0).all()
            and torch.isfinite(self.bias).all()
            and not lost.any()
        ):
            raise ValueError(
                "calibration scales must stay positive and finite, and biases finite and, unless 0, nonzero, in float32"
            )
        self.calibrated = bool((self.scale != 1).any() or (self.bias != 0).any())


class LabelConfig:
    """Prompt, label tokens, scoring and calibration of a label-token checkpoint."""

    # The parts of ``prompt_template`` a request fills in, each exactly once.
    slots: ClassVar[tuple[str, ...]] = (_TEXT,)

    def __init__(
        self,
        prompt_template: str,
        labels: Mapping[str, str | int],
        none_label: str | int | None,
        scoring: str,
        calibration: Mapping[str, Mapping[str, float]] | None,
    ) -> None:
        for slot in self.slots:
            if not isinstance(prompt_template, str) or prompt_template.count(slot) != 1:
                raise ValueError(f"prompt_template must contain exactly one {slot} slot")
        if not isinstance(labels, Mapping) or not 1 <= len(labels) <= MAX_LABELS:
            raise ValueError(f"labels must map 1 to {MAX_LABELS} question names to label tokens")
        has_none = none_label is not None
        check_scoring(scoring, label_tokens=len(labels) + has_none, has_none=has_none)
        self.calibration = Calibration(tuple(labels), dict(calibration or {}))
        self.has_calibration = calibration is not None
        self.prompt_template, self.scoring = prompt_template, scoring
        self.names = tuple(labels)
        self.tokens = (*labels.values(), *(() if none_label is None else (none_label,)))
        self.has_none = has_none

    def literals(self) -> list[str]:
        """The template's own text around its slots."""
        return re.split("|".join(map(re.escape, self.slots)), self.prompt_template)

    def render(self, text: str, instructions: str = "") -> str:
        """The prompt for ``text``. Filled in one pass, so a slot's name inside a value stays literal text."""
        values = {_TEXT: text, _INSTRUCTIONS: instructions}
        parts = re.split("|".join(f"({re.escape(slot)})" for slot in self.slots), self.prompt_template)
        return "".join(values[part] if part in self.slots else part for part in parts if part)

    def token_ids(self, tokenizer: Any) -> tuple[int, ...]:
        """Each label is one token right after the rendered prompt (or given as its token id)."""
        context = self.render("x", "x")
        base = tokenizer.encode(context, add_special_tokens=False)
        ids = []
        for token in self.tokens:
            if type(token) is int:
                if not 0 <= token < len(tokenizer):
                    raise ValueError(f"Label token id {token} is outside the tokenizer's {len(tokenizer)} ids")
                ids.append(token)
                continue
            if not isinstance(token, str):
                raise ValueError(f"Label token {token!r} must be a string or a token id")
            full = tokenizer.encode(context + token, add_special_tokens=False)
            if len(full) != len(base) + 1 or full[: len(base)] != base:
                raise ValueError(f"Label token {token!r} is not one token after the prompt template")
            ids.append(full[-1])
        if len(set(ids)) != len(ids):
            raise ValueError("Label tokens must have distinct token ids")
        return tuple(ids)

    def probabilities(
        self,
        logits: torch.Tensor,
        inactive: torch.Tensor | None = None,
        calibration: Calibration | None = None,
        scoring: str | None = None,
    ) -> torch.Tensor:
        """``[rows, len(names)]`` label probabilities from ``[rows, len(tokens)]`` label logits.

        A label token whose logit is -inf, or that ``inactive`` (``[len(tokens)]``) marks, is left out of the softmax
        and its label has probability 0. Unless ``inactive`` is given, each row needs a finite logit: ``none_label``'s
        with sigmoid scoring. With ``inactive``, each row is an exclusive choice among the other tokens: once each
        label is calibrated, the scores and ``none_label``'s probability are rescaled to sum to one. ``calibration``
        and ``scoring`` are the rows' own, the model YAML's by default.
        """
        calibration = self.calibration if calibration is None else calibration
        logits = logits.float()
        if inactive is not None:
            logits = logits.masked_fill(inactive.to(logits.device), float("-inf"))
        count = len(self.names)
        if (scoring or self.scoring) == "sigmoid":
            margin = logits[:, :count] - logits[:, -1:]
        else:
            margin = logits[:, :count] - _logsumexp_of_others(logits)[:, :count]
        calibrated = calibration.scale.to(logits.device) * margin + calibration.bias.to(logits.device)
        if inactive is None:
            return torch.sigmoid(calibrated)
        excluded = torch.isneginf(logits[:, :count])
        if not calibration.calibrated:
            return torch.sigmoid(calibrated).masked_fill(excluded, 0.0)
        log_scores = torch.nn.functional.logsigmoid(calibrated).masked_fill(excluded, float("-inf"))
        if self.has_none:
            none = logits[:, -1:] - torch.logsumexp(logits, -1, keepdim=True)
            return torch.softmax(torch.cat((log_scores, none), -1), -1)[:, :count]
        return torch.softmax(log_scores, -1).masked_fill(excluded, 0.0)

    def parse_questions(self, schema: Mapping[str, Any] | None) -> tuple[Question, ...]:
        if not isinstance(schema, Mapping) or not 1 <= len(schema) <= MAX_LABELS:
            raise InvalidInputError(f"Decisions require 1 to {MAX_LABELS} questions")
        questions = []
        for qid, definition in schema.items():
            if not isinstance(qid, str) or not qid or not isinstance(definition, Mapping):
                raise InvalidInputError("Decision questions need nonempty string IDs and object definitions")
            if set(definition) - {"type", "name", "instructions", "criteria"}:
                raise InvalidInputError("Decision questions accept only type, name, instructions and criteria")
            if definition.get("type") != "noul" or definition.get("criteria") is not None:
                raise InvalidInputError("This model answers predicate questions only")
            name = definition.get("name", qid)
            if not isinstance(name, str) or name not in self.names:
                raise InvalidInputError(f"Unknown question name {name!r}; the model's names are {list(self.names)}")
            questions.append(Question(qid, "noul", "", ("false", "true"), ("", ""), (), {**definition, "name": name}))
        return tuple(questions)


class _Scoring:
    """How one set of weights, the base checkpoint's or one adapter's, scores its rows.

    ``segments`` maps each segment to its row of ``outside``, which marks the label tokens the segment leaves out.
    """

    def __init__(self, labels: LabelConfig, config: ScoringConfig | None = None) -> None:
        self.calibration, self.mode = labels.calibration, labels.scoring
        self.version: str | None = None
        self.segments: dict[str, int] | None = None
        self.outside: torch.Tensor | None = None
        if config is None:
            return
        self.version = config.version
        if config.scoring is not None:
            self.mode = config.scoring
        if config.calibration is not None:
            self.calibration = Calibration(
                labels.names,
                {name: {"scale": scale, "bias": bias} for name, (scale, bias) in config.calibration.items()},
            )
        if config.segments is not None:
            self.segments = {name: row for row, name in enumerate(config.segments)}
            self.outside = torch.tensor(
                [
                    [name not in applicable for name in labels.names] + [False] * labels.has_none
                    for applicable in config.segments.values()
                ],
                dtype=torch.bool,
            )


class _FetchedLora:
    """One adapter as ``fetch_lora`` read it, staged for ``load_lora`` to attach exactly those files.

    The registry fetches, may evict a resident adapter to make room, and only then attaches. Reading the
    directory again at attach would let files overwritten in between (a configuration fetch already
    refused) fail the attach after the eviction. ``head`` and ``blocks`` are the adapter's label rows and
    weight blocks as read; they stay unstaged (``*_ready`` false) only when there is no engine yet — the
    preload fetch at load — where no eviction can intervene and ``load_lora`` reads them as before.
    """

    def __init__(
        self,
        directory: str,
        config: tuple[list[int] | None, torch.Tensor, _Scoring],
        head: torch.Tensor | None = None,
        blocks: Any = None,
        ready: bool = False,
    ) -> None:
        self.directory = directory
        self.config = config
        self.head = head
        self.blocks = blocks
        self.head_ready = ready
        self.blocks_ready = ready


class QwenLabelTokenAdapter(DecisionBatchAdapter):
    """Score every named label of a fine-tuned Qwen3.5 classification head in one in-process forward."""

    spec: ClassVar[AdapterSpec] = AdapterSpec(
        inputs=("text",),
        outputs=("json",),
        unload_fields=("_engine", "_graphs", "_tokenizer", "_inactive"),
        surfaces=("decisions", "fixed_questions"),
    )
    label_config: ClassVar[type[LabelConfig]] = LabelConfig
    # Whether ``max_prompt_tokens`` may cut a long prompt.
    cuts_prompts: ClassVar[bool] = True

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        prompt_template: str,
        labels: dict[str, str | int],
        none_label: str | int | None = None,
        scoring: str = "softmax",
        calibration: dict[str, dict[str, float]] | None = None,
        linear: str = "bf16",
        max_prompt_tokens: int | None = None,
        max_seq_length: int | None = None,
        max_forward_tokens: int = 2048,
        clean_text: bool = False,
        reuse_prefix: bool = True,
        graph_tokens: Sequence[int] = (),
        allow_eager_rows: bool = False,
        revision: str | None = None,
        lora_paths: dict[str, str] | None = None,
        lora_revisions: dict[str, str | None] | None = None,
        preload_loras: list[str] | None = None,
        max_loaded_loras: int = MAX_LORA_SLOTS,
        lora_rank: int = 8,
        **kwargs: Any,
    ) -> None:
        _ = kwargs
        if linear not in ("bf16", "fp8_triton"):
            raise ValueError("linear must be bf16 or fp8_triton")
        if lora_paths:
            if not isinstance(lora_paths, dict) or any(
                not isinstance(k, str) or not k or not isinstance(v, str) or not v for k, v in lora_paths.items()
            ):
                raise ValueError("lora_paths must map nonempty aliases to nonempty sources")
            if any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", alias) for alias in lora_paths):
                raise ValueError("LoRA served names may contain only letters, digits, dots, underscores, and hyphens")
            if any(alias in lora_paths.values() and alias != source for alias, source in lora_paths.items()):
                raise ValueError("A LoRA served name cannot shadow another declared source id")
            if type(max_loaded_loras) is not int or not 1 <= max_loaded_loras <= MAX_LORA_SLOTS:
                raise ValueError(f"max_loaded_loras must be between 1 and {MAX_LORA_SLOTS}")
            if type(lora_rank) is not int or not 1 <= lora_rank <= 64:
                raise ValueError("lora_rank must be between 1 and 64")
        validate_preload_loras(lora_paths, preload_loras)
        preloaded = frozenset((lora_paths or {})[name] for name in preload_loras or ())
        if len(preloaded) > max_loaded_loras:
            raise ValueError("preload_loras must not name more adapters than SIE_MAX_LORAS_PER_MODEL")
        if len(preloaded) == max_loaded_loras and set((lora_paths or {}).values()) - preloaded:
            raise ValueError("Adapters outside preload_loras need at least one slot that no preload occupies")
        if max_seq_length is None:
            max_seq_length = 512
        if type(max_seq_length) is not int or not 1 <= max_seq_length <= 16384:
            raise ValueError("max_seq_length must be between 1 and 16384")
        if type(max_forward_tokens) is not int or not max_seq_length <= max_forward_tokens <= MAX_ITEM_TOKENS:
            raise ValueError("max_forward_tokens must cover one full row and be at most 32768")
        if max_prompt_tokens is not None and not self.cuts_prompts:
            raise ValueError("max_prompt_tokens would cut a rule or its text; max_seq_length refuses a longer prompt")
        if max_prompt_tokens is not None and (
            type(max_prompt_tokens) is not int or not 1 <= max_prompt_tokens <= max_seq_length
        ):
            raise ValueError("max_prompt_tokens must be between 1 and max_seq_length")
        if any(type(tokens) is not int or not 1 <= tokens <= max_forward_tokens for tokens in graph_tokens or ()):
            raise ValueError("graph_tokens must be token counts between 1 and max_forward_tokens")
        if type(allow_eager_rows) is not bool:
            raise ValueError("allow_eager_rows must be true or false")
        if type(clean_text) is not bool:
            raise ValueError("clean_text must be true or false")
        self._config = self.label_config(prompt_template, labels, none_label, scoring, calibration)
        self._model_name_or_path, self._revision = str(model_name_or_path), revision
        self._linear = linear
        self._max_seq_length, self._max_forward_tokens = max_seq_length, max_forward_tokens
        self._max_prompt_tokens = max_prompt_tokens
        self._clean_text = clean_text
        self._reuse_prefix = bool(reuse_prefix)
        self._graph_tokens = tuple(sorted(graph_tokens or ()))
        self._allow_eager_rows = allow_eager_rows
        # Forwards no recorded graph fits; the worker reports its growth as sie.worker.cuda_graph.eager_forwards.
        self.eager_forwards = 0
        self._lora_aliases: dict[str, str] = dict(lora_paths or {})
        if any(
            pin is not None and (not isinstance(pin, str) or not is_immutable_revision(pin))
            for pin in (lora_revisions or {}).values()
        ):
            raise ValueError("LoRA revisions must be immutable 40-hex commits")
        self._lora_revisions = {source: (lora_revisions or {}).get(source) for source in self._lora_aliases.values()}
        # The directory each declared source was last fetched to; a load attaches only that one.
        self._lora_fetched: dict[str, str] = {}
        # What that fetch read of each adapter, consumed by the next attach of the same directory.
        self._lora_staged: dict[str, _FetchedLora] = {}
        self._preloaded = preloaded
        self._max_loaded_loras, self._lora_rank = max_loaded_loras, lora_rank
        self._lora_slots: dict[str, int] = {}
        # Per slot, the label tokens its adapter leaves out; the last row is the base model's and stays clear.
        self._inactive: torch.Tensor | None = None
        self._restricted: dict[int, torch.Tensor] = {}
        self._base_scoring = _Scoring(self._config)
        self._slot_scoring: dict[int, _Scoring] = {}
        self._leases: dict[str, int] = {}
        self._draining: set[str] = set()
        self._lora_lock = threading.Condition()
        self._load_lock = threading.Lock()
        self._load_stream: Any = None
        self._primed: dict[int, tuple[list[Item], ExtractOutput]] = {}
        self._primed_lock = threading.Lock()
        self._label_ids: tuple[int, ...] = ()
        self._graph_lock = threading.Lock()
        self._launch_lock = threading.Lock()
        self._engine: Any = None
        self._slot_bytes = 0
        self._footprint = 0
        self._graphs: Any = None
        self._tokenizer: Any = None
        self._device: str | None = None
        self._ids: dict[str, list[int]] = {}
        self._ids_bytes = 0
        self._ids_lock = threading.Lock()
        self._suffix_ids: list[int] = []
        self._escapes: list[str] = []
        self._escape_starts: frozenset[str] = frozenset()

    def load(self, device: str) -> None:
        from transformers import AutoTokenizer

        from sie_server.adapters import _qwen3_5_fast as fast

        cuda = device.startswith("cuda")
        linear = self._linear if cuda else "bf16"
        if linear == "fp8_triton":
            capability = torch.cuda.get_device_capability(device)
            if capability < _FP8_CAPABILITY:
                raise ValueError(
                    f"linear fp8_triton needs a GPU of CUDA compute capability 8.9 (Ada) or newer; {device} has "
                    f"{capability[0]}.{capability[1]}. Use linear bf16 there"
                )
        directory = resolve_checkpoint(self._model_name_or_path, revision=self._revision, allow_patterns=_FILES)
        reserved = _reserved(device)
        install_transformers_security_fixes()
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
        escapes: list[str] = [str(token) for token in tokenizer.all_special_tokens]
        escapes.sort(key=len, reverse=True)
        spelled = spelled_across(self._config.literals(), escapes)
        if spelled is not None:
            raise ValueError(f"prompt_template: a value could spell {spelled} together with the text around its slot")
        base_scoring = self._read_scoring(directory)
        label_ids = self._config.token_ids(tokenizer)
        self._label_ids = tuple(label_ids)
        prefix, suffix = self._config.prompt_template.split(_TEXT, 1)
        prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"] if prefix else []
        self._suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"] if suffix else []
        if self._max_prompt_tokens is not None and self._max_prompt_tokens <= len(prefix_ids) + len(self._suffix_ids):
            raise ValueError("max_prompt_tokens must hold the whole prompt template and at least one token of text")
        shared_prefix = self._shared_prefix(tokenizer) if self._reuse_prefix else []
        if cuda:
            self._check_graphs_cover_rows(len(shared_prefix))
        # Before the base weights, so an adapter that cannot be fetched fails the load in seconds, not minutes.
        preloads = {source: self.fetch_lora(source) for source in sorted(self._preloaded)}
        engine = fast.Engine(fast.Model(directory, label_ids, device, linear))
        if self._lora_aliases:
            self._slot_bytes = engine.m.enable_lora(self._max_loaded_loras, self._lora_rank)
            self._inactive = torch.zeros(
                self._max_loaded_loras + 1, len(label_ids), dtype=torch.bool, device=engine.m.head.device
            )
        self._escapes, self._escape_starts = escapes, frozenset(token[0] for token in escapes if token)
        self._base_scoring = base_scoring
        self._engine, self._tokenizer, self._device = engine, tokenizer, device
        self._graphs = None
        row_limit = min(self._max_prompt_tokens or self._max_seq_length, self._max_seq_length)
        with torch.inference_mode():
            engine.prime(
                max(row_limit, min(self._max_forward_tokens, max(self._graph_tokens, default=self._max_forward_tokens)))
            )
            if self._reuse_prefix and cuda:
                engine.set_prefix(shared_prefix)
        if cuda:
            self._warm_up(tokenizer)
        for source, fetched in preloads.items():
            self.load_lora(source, source=fetched)
        self._footprint = _reserved(device) - reserved

    def _check_graphs_cover_rows(self, prefix: int) -> None:
        """Refuse graphs that the longest accepted row, less the ``prefix`` tokens it shares, does not fit."""
        if not self._graph_tokens or self._allow_eager_rows:
            return
        longest = min(self._max_prompt_tokens or self._max_seq_length, self._max_seq_length) - prefix
        if longest > self._graph_tokens[-1]:
            raise ValueError(
                f"graph_tokens reach {self._graph_tokens[-1]} tokens, but a row can have {longest} after the shared "
                f"prefix and would run eagerly. Add a bucket of at least {longest}, lower max_prompt_tokens or "
                "max_seq_length, or set allow_eager_rows"
            )

    def warmup(self) -> None:
        """Record the CUDA graphs; the model loader holds every recording off while ``load`` runs."""
        if self._engine is None or not self._graph_tokens or not str(self._device).startswith("cuda"):
            return
        from sie_server.adapters import _qwen3_5_fast as fast

        reserved = _reserved(self._device)
        row_limit = min(self._max_prompt_tokens or self._max_seq_length, self._max_seq_length)
        sample = [
            self._tokenizer.encode(self._config.render("warm up " * (i % 24), "warm up"), add_special_tokens=False)[
                :row_limit
            ]
            for i in range(512)
        ]
        graphs = fast.PackedGraphs(self._engine, self._graph_tokens, row_limit, self._engine.m.head.device)
        with torch.inference_mode():
            graphs.capture(sample)
        self._graphs = graphs
        self._footprint += _reserved(self._device) - reserved

    def memory_footprint(self) -> int:
        """Device memory the load and warm-up reserved: weights, LoRA slots, prefix state and CUDA graph pools."""
        return self._footprint if self._engine is not None else 0

    def unload(self) -> None:
        with self._lora_lock:
            self._lora_slots.clear()
            self._lora_staged.clear()
            self._lora_fetched.clear()
            self._restricted.clear()
            self._slot_scoring.clear()
            self._leases.clear()
            self._draining.clear()
            self._lora_lock.notify_all()
        with self._primed_lock:
            self._primed.clear()
        with self._ids_lock:
            self._ids, self._ids_bytes = {}, 0
        self._load_stream, self._footprint = None, 0
        super().unload()

    def _shared_prefix(self, tokenizer: Any) -> list[int]:
        """Leading token ids that the template gives every prompt, judged on very different texts.

        The engine reuses them only for rows that start with them, so a wrong guess costs speed, not results.
        """
        probes = ("a", "1", "!", " ", "\n", "Hello world", "你好", "\U0001f600", "x" * 64, "")
        encoded = tokenizer([self._render(probe, probe) for probe in probes], add_special_tokens=False)["input_ids"]
        common = list(encoded[0])
        for ids in encoded[1:]:
            size = 0
            while size < min(len(common), len(ids)) and common[size] == ids[size]:
                size += 1
            common = common[:size]
        limit = min(self._max_prompt_tokens or self._max_seq_length, self._max_seq_length)
        return common[: limit - 1]

    def _warm_up(self, tokenizer: Any) -> None:
        """Run one forward per power-of-two token count, so kernel autotuning happens at load, not on a request."""
        limit = min(self._max_prompt_tokens or self._max_seq_length, self._max_seq_length)
        rows = [
            tokenizer.encode(self._config.render("warm up " * words, "warm up"), add_special_tokens=False)
            for words in (2, 10, 20, 40, 80)
        ]
        rows = [row[:limit] for row in rows]
        bucket = 16
        while bucket // 2 < self._max_forward_tokens:
            target = min(bucket, self._max_forward_tokens)
            for mixed in (True, False):
                batch, used = [], 0
                for i in itertools.count():
                    row = rows[i % len(rows)] if mixed else rows[0]
                    if used + len(row) > target:
                        break
                    batch.append(row)
                    used += len(row)
                self.label_logits(batch or [rows[0][:target]])
            bucket *= 2
        torch.cuda.synchronize()

    def extract_items_share_batches(self) -> bool:
        """An ``extract`` batch is one forward of short rows that answers every item at once."""
        return True

    def supports_lora(self) -> bool:
        return bool(self._lora_aliases)

    def supports_hot_lora_reload(self) -> bool:
        return bool(self._lora_aliases)

    def max_loras_per_batch(self) -> int | None:
        """Every row carries its own adapter slot, so a batch can use every slot and the base model."""
        return self._max_loaded_loras + 1 if self._lora_aliases else None

    def extract_groups_share_one_call(self) -> bool:
        """One forward answers every configuration of a batch, each row with its own adapter."""
        return True

    def lora_runtime_config(self) -> LoraRuntimeConfig | None:
        if not self._lora_aliases:
            return None
        return LoraRuntimeConfig(dict(self._lora_aliases), self._preloaded, self._preloaded, self._max_loaded_loras)

    def _lora_source(self, name: str) -> str:
        source = self._lora_aliases.get(name, name)
        if source not in self._lora_revisions:
            raise LoraUnavailableError("LoRA is not declared for this profile")
        return source

    def fetch_lora(self, lora_path: str, revision: str | None = None) -> str:
        canonical = self._lora_source(lora_path)
        pinned = self._lora_revisions[canonical]
        if revision is not None and revision != pinned:
            raise ValueError("LoRA revision differs from the declared source")
        directory = resolve_lora_source(canonical, pinned, optional=_ADAPTER_FILES)
        # The registry may evict an adapter to make room once the files are fetched; a refusal comes before that.
        read = self._read_adapter_config(directory)
        # Stage what was read so the attach after an eviction cannot meet different files: a directory
        # overwritten in between fails here, before anything is evicted, never half-way through the attach.
        # The preload fetch runs before the engine exists, so it stages only the config validation and
        # load_lora reads config, head and weights together at attach as before; no eviction can intervene there.
        head: torch.Tensor | None = None
        blocks: Any = None
        ready = self._engine is not None
        if ready:
            head = self._read_head(directory, read[0])
            blocks = self._engine.m.read_lora(directory)
        self._lora_fetched[canonical] = str(directory)
        self._lora_staged[canonical] = _FetchedLora(str(directory), read, head, blocks, ready)
        return str(directory)

    def _read_head(self, directory: Path, order: list[int] | None) -> torch.Tensor | None:
        """An adapter's own label rows, reordered to this model's labels; ``None`` without its own rows."""
        if order is None:
            return None
        engine = self._engine
        weight = torch.load(directory / "head.pt", map_location="cpu", weights_only=True)["weight"]
        if engine is None or tuple(weight.shape) != (len(order), engine.m.head.shape[1]):
            raise ValueError("The adapter's head.pt and label_tokens.json do not match this model's labels")
        return weight[[order.index(token) for token in self._label_ids]]

    def discard_lora_source(self, lora_path: str) -> None:
        canonical = self._lora_aliases.get(lora_path, lora_path)
        self._lora_staged.pop(canonical, None)
        self._lora_fetched.pop(canonical, None)

    def load_lora(self, lora_path: str, revision: str | None = None, *, source: str | None = None) -> int:
        """Write a declared adapter into a free slot while the model serves; returns the bytes one slot holds.

        The file is read before any lock. A free slot is read by no row once the forwards queued before it was freed
        have run, so the copy and the slot's prefix state run on their own stream while recorded graphs keep
        replaying, and the slot is published only when they are done.
        """
        self._check_decision_loaded()
        canonical = self._lora_source(lora_path)
        if revision is not None and revision != self._lora_revisions[canonical]:
            raise ValueError("LoRA revision differs from the declared source")
        if source is not None and source != self._lora_fetched.get(canonical):
            raise LoraUnavailableError("LoRA source must be the directory fetched for this declaration")
        directory = Path(source if source is not None else self.fetch_lora(canonical, revision))
        engine = self._engine
        # Attach what fetch_lora staged, not whatever the directory holds now (see _FetchedLora). A load
        # with no staged fetch — a second load of a resident adapter — reads the directory as before.
        staged = self._lora_staged.pop(canonical, None)
        if staged is not None and staged.directory == str(directory) and staged.head_ready and staged.blocks_ready:
            order, inactive, scoring = staged.config
            head, blocks = staged.head, staged.blocks
        else:
            # The preload fetch ran before the engine existed and staged only the config validation, so
            # read config, head and weights together here; they must come from one directory read.
            order, inactive, scoring = self._read_adapter_config(directory)
            head = self._read_head(directory, order)
            blocks = engine.m.read_lora(directory)
        restricted = bool(inactive.any())
        with self._load_lock:
            with self._lora_lock:
                self._lora_lock.wait_for(lambda: canonical not in self._draining)
                resident = canonical in self._lora_slots
                free = sorted(set(range(self._max_loaded_loras)) - set(self._lora_slots.values()))
            if not resident:
                if not free:
                    raise LoraUnavailableError("LoRA slots are full; evict before attaching")
                with self._writing_slot():
                    engine.m.place_lora(free[0], blocks, head)
                    if self._inactive is not None:
                        self._inactive[free[0]].copy_(inactive)
                    if self._reuse_prefix:
                        engine.refresh_prefix(free[0])
                with self._lora_lock:
                    self._lora_slots[canonical] = free[0]
                    self._slot_scoring[free[0]] = scoring
                    if restricted:
                        self._restricted[free[0]] = inactive
        return self._slot_bytes

    @contextlib.contextmanager
    def _writing_slot(self) -> Iterator[None]:
        """Order writes to a free LoRA slot after the forwards queued before it was freed: on CUDA on a stream of
        their own, elsewhere on the device's only queue, between two forwards.
        """
        if not str(self._device).startswith("cuda"):
            with self._launch_lock, torch.inference_mode():
                yield
            return
        if self._load_stream is None:
            self._load_stream = torch.cuda.Stream(device=self._device)
        stream = self._load_stream
        with self._graph_lock, self._launch_lock:
            stream.wait_stream(torch.cuda.current_stream(self._device))
        with self._launch_lock, torch.inference_mode(), torch.cuda.stream(stream):
            yield
        stream.synchronize()

    def _read_scoring(self, directory: Path) -> _Scoring:
        config = read_scoring_config(
            directory,
            self._config.names,
            has_none=self._config.has_none,
            yaml_calibration=self._config.has_calibration,
        )
        return _Scoring(self._config, config)

    def _read_adapter_config(self, directory: Path) -> tuple[list[int] | None, torch.Tensor, _Scoring]:
        """An adapter's label row order (None without its own rows), left-out label tokens and scoring."""
        self._check_base_revision(directory)
        order, inactive = None, torch.zeros(len(self._label_ids), dtype=torch.bool)
        present = [(directory / name).is_file() for name in _HEAD_FILES]
        if any(present) and not all(present):
            raise ValueError("An adapter's head.pt needs its label_tokens.json, and the other way round")
        if all(present):
            tokens = json.loads((directory / "label_tokens.json").read_text())
            order = tokens["label_token_ids"]
            if sorted(order) != sorted(self._label_ids):
                raise ValueError("The adapter's head.pt and label_tokens.json do not match this model's labels")
            if "active_label_token_ids" in tokens:
                inactive = self._inactive_labels(tokens["active_label_token_ids"])
        scoring = self._read_scoring(directory)
        if scoring.segments is not None and scoring.outside is not None:
            minimum = minimum_segment_labels(has_none=self._config.has_none)
            scored = (~(scoring.outside | inactive))[:, : len(self._config.names)].sum(-1).tolist()
            for name, count in zip(scoring.segments, scored, strict=True):
                if count < minimum:
                    raise ValueError(
                        f"segment {name!r} must keep at least {minimum} of the labels in this adapter's"
                        " active_label_token_ids"
                    )
        return order, inactive, scoring

    def _check_base_revision(self, directory: Path) -> None:
        """Refuse an adapter whose PEFT config records another commit of this model's repository as its base."""
        path = directory / "adapter_config.json"
        if self._revision is None or not is_immutable_revision(self._revision) or not path.is_file():
            return
        config = json.loads(path.read_text())
        if not isinstance(config, dict) or config.get("base_model_name_or_path") != self._model_name_or_path:
            return
        recorded = config.get("revision")
        if isinstance(recorded, str) and is_immutable_revision(recorded) and recorded != self._revision:
            raise ValueError(
                f"The adapter was trained on revision {recorded} of its base model; this model serves {self._revision}"
            )

    def _inactive_labels(self, active: Any) -> torch.Tensor:
        """The model's label tokens, in its order, that an adapter's ``active_label_token_ids`` leaves out."""
        ids, none = self._label_ids, self._label_ids[-1] if self._config.has_none else None
        needed = "none_label's and at least one other" if none is not None else "at least two"
        if (
            not isinstance(active, list)
            or any(type(token) is not int or token not in ids for token in active)
            or len(set(active)) != len(active)
            or (none is not None and none not in active)
            or len(active) < 2
        ):
            raise ValueError(f"active_label_token_ids must list distinct token ids of this model's labels: {needed}")
        return torch.tensor([token not in active for token in ids], dtype=torch.bool)

    def unload_lora(self, lora_name: str) -> None:
        """Free an adapter's slot once the calls that leased it return; new calls are refused meanwhile."""
        canonical = self._lora_source(lora_name)
        with self._lora_lock:
            if canonical not in self._lora_slots:
                raise LoraUnavailableError("Runtime LoRA is not resident")
            if canonical in self._draining:
                raise LoraUnavailableError("Runtime LoRA is already being evicted")
            self._draining.add(canonical)
            try:
                if not self._lora_lock.wait_for(lambda: not self._leases.get(canonical), timeout=_DRAIN_S):
                    raise TimeoutError("Active LoRA requests did not drain before eviction")
                slot = self._lora_slots.pop(canonical)
                self._restricted.pop(slot, None)
                self._slot_scoring.pop(slot, None)
            finally:
                self._draining.discard(canonical)
                self._lora_lock.notify_all()

    def set_active_lora(self, lora_name: str | None) -> None:
        """Check that ``lora_name`` can be selected now; each call selects its own adapter."""
        if lora_name is not None:
            with self._lease(lora_name):
                pass

    @contextlib.contextmanager
    def _lease(self, name: str | None) -> Iterator[tuple[int | None, _Scoring]]:
        """Hold ``name``'s slot (None for the base model) until the block ends, so it is not evicted under a call.

        The slot comes with the scoring published with its weights.
        """
        if name is None:
            yield None, self._base_scoring
            return
        if not self._lora_aliases:
            raise InvalidInputError("This model serves no LoRA adapters")
        try:
            canonical = self._lora_source(name)
        except LoraUnavailableError as error:
            raise InvalidInputError(str(error)) from error
        with self._lora_lock:
            slot = self._lora_slots.get(canonical)
            if slot is None or canonical in self._draining:
                raise LoraUnavailableError("The declared LoRA is loading or draining; retry the request")
            scoring = self._slot_scoring[slot]
            self._leases[canonical] = self._leases.get(canonical, 0) + 1
        try:
            yield slot, scoring
        finally:
            with self._lora_lock:
                count = self._leases.pop(canonical, 0) - 1
                if count > 0:
                    self._leases[canonical] = count
                self._lora_lock.notify_all()

    def _split_lora(self, options: dict[str, Any] | None) -> tuple[str | None, dict[str, Any] | None]:
        if not isinstance(options, dict):
            return None, options
        try:
            selection, rest = split_lora_selection(options)
        except InvalidLoraSelectionError as error:
            raise InvalidInputError(str(error)) from error
        return selection.value, rest

    def prime_extract_groups(self, groups: Sequence[Mapping[str, Any]]) -> None:
        """Score the rows of every configuration of one batch in one forward, each row with its own adapter.

        Each configuration's output waits for the worker's own call with the same ``items``. A configuration whose
        adapter cannot be leased, or that cannot be read, is left to that call, which reports it.
        """
        with contextlib.ExitStack() as leases:
            plans = []
            for group in groups:
                try:
                    name, options = self._split_lora(group.get("options"))
                    slot, scoring = leases.enter_context(self._lease(name))
                    call = self._plan(
                        group["items"],
                        group.get("labels"),
                        group.get("output_schema"),
                        group.get("instruction"),
                        options,
                        slot,
                        scoring,
                    )
                except (InvalidInputError, InputTooLongError, LoraUnavailableError):
                    continue
                plans.append((group["items"], call, -1 if slot is None else slot))
            if len(plans) < 2:
                return
            rows = [row for _items, call, _slot in plans for row in call.rows]
            slots = [slot for _items, call, slot in plans for _row in call.rows]
            logits = self.label_logits(rows, slots if any(slot >= 0 for slot in slots) else None).float().cpu()
            start = 0
            for items, call, _slot in plans:
                output = self._answer_call(call, logits[start : start + len(call.rows)])
                start += len(call.rows)
                with self._primed_lock:
                    if len(self._primed) >= _MAX_PRIMED:
                        self._primed.clear()
                    self._primed[id(items)] = (items, output)

    def _check_decision_loaded(self) -> None:
        if self._engine is None or self._tokenizer is None:
            raise RuntimeError(ERR_NOT_LOADED)

    def _parse_questions(self, schema: dict[str, Any] | None) -> tuple[Question, ...]:
        return self._config.parse_questions(schema)

    def _extract_questions(
        self,
        labels: list[str] | None,
        output_schema: dict[str, Any] | None,
        instruction: str | None,
        options: dict[str, Any] | None,
    ) -> tuple[Question, ...]:
        """Classification labels name the model's own labels: one predicate each, at its position.

        With ``multi_label`` false, the labels are an exclusive choice: see ``_unrequested``.
        """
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
            if "hypothesis_template" in rest:
                raise InvalidInputError("This model scores its own labels and reads no hypothesis_template")
        named = {str(index): {"type": "noul", "name": label} for index, label in enumerate(labels)}
        questions = super()._extract_questions(None, named, instruction, rest)
        if isinstance(options, dict) and options.get("multi_label") is False and len(set(labels)) != len(labels):
            raise InvalidInputError("An exclusive choice names each label once")
        return questions

    def _unrequested(
        self, labels: list[str] | None, options: dict[str, Any] | None, slot: int | None, scoring: _Scoring
    ) -> torch.Tensor | None:
        """Label tokens an exclusive classification leaves out of its softmax, or None.

        Classification with ``multi_label`` false and more than one label scores the requested labels that ``slot``'s
        adapter scores against each other and ``none_label`` only, so their probabilities and ``none_label``'s sum to
        one. Without ``none_label``, at least one requested label must be one the adapter scores; with segments, that
        depends on the item: see ``_unscored_segments``. Sigmoid scoring has no exclusive choice.
        """
        if labels is None or len(labels) < 2 or not isinstance(options, dict) or options.get("multi_label", True):
            return None
        if scoring.mode == "sigmoid":
            raise InvalidInputError("Sigmoid scoring scores each label on its own; it has no exclusive choice")
        requested = set(labels)
        inactive = torch.tensor(
            [name not in requested for name in self._config.names] + [False] * self._config.has_none, dtype=torch.bool
        )
        if scoring.segments is not None:
            return inactive
        left_out = None if slot is None else self._restricted.get(slot)
        if not self._config.has_none and bool((inactive if left_out is None else inactive | left_out).all()):
            raise InvalidInputError(_NONE_SCORED)
        return inactive

    def _unscored_segments(self, inactive: torch.Tensor | None, slot: int | None, scoring: _Scoring) -> frozenset[str]:
        """Segments in which an exclusive choice has labels that apply, but none that ``slot``'s adapter scores.

        ``none_label`` always leaves something to score, and a choice with no label that applies is answered by none.
        """
        if inactive is None or scoring.segments is None or scoring.outside is None or self._config.has_none:
            return frozenset()
        left_out = None if slot is None else self._restricted.get(slot)
        if left_out is None:
            return frozenset()
        requested = scoring.outside | inactive
        unscored = (~requested.all(-1) & (requested | left_out).all(-1)).tolist()
        return frozenset(name for name, row in scoring.segments.items() if unscored[row])

    def _render(self, state: Any, instructions: str = "") -> str:
        """The prompt for one input; ``instructions`` fill a prompted model's slot and are otherwise unused."""
        if not isinstance(state, str):
            raise InvalidInputError("This model reads one text, not messages or a JSON state")
        # The tokenizer fails the whole batch on text it cannot convert; only this input is at fault.
        if not valid_unicode(state):
            raise InvalidInputError("The input is not valid Unicode text")
        if self._clean_text:
            state = in_plain_letters(state)  # before the escapes: it can spell a special token
        if self._max_prompt_tokens is not None:
            state = state[: _CHARS_PER_TOKEN_BOUND * self._max_prompt_tokens]
        return self._config.render(self._neutralized(state), self._neutralized(instructions))

    def _neutralized(self, text: str) -> str:
        return neutralize(text, self._escapes) if any(char in text for char in self._escape_starts) else text

    def _encode(self, prompts: Sequence[str]) -> list[list[int]]:
        """Token ids of rendered prompts, cut to ``max_prompt_tokens``; cached so the cost hook's work is reused.

        Only tokenizing takes the tokenizer lock: the inference thread finds its prompts cached by the cost hook and
        must not queue behind request threads that are tokenizing new ones. Rows that ``extract`` refuses are not
        cached, and the cache keeps at most ``_ID_CACHE_BYTES`` of prompts and ids, oldest dropped first.
        """
        cache = self._ids
        found = [cache.get(p) for p in prompts]
        missing = list(dict.fromkeys(p for p, ids in zip(prompts, found, strict=True) if ids is None))
        fresh: dict[str, list[int]] = {}
        if missing:
            with self._tokenizer_guard():
                encoded = self._tokenizer(missing, add_special_tokens=False)["input_ids"]
            fresh = {prompt: self._cut(ids) for prompt, ids in zip(missing, encoded, strict=True)}
            with self._ids_lock:
                cache = self._ids
                for prompt, ids in fresh.items():
                    if 0 < len(ids) <= self._max_seq_length and prompt not in cache:
                        cache[prompt] = ids
                        self._ids_bytes += _cached_bytes(prompt, ids)
                if self._ids_bytes > _ID_CACHE_BYTES:
                    for prompt in list(cache):
                        if self._ids_bytes <= _ID_CACHE_BYTES // 2:
                            break
                        self._ids_bytes -= _cached_bytes(prompt, cache.pop(prompt))
        return [fresh[p] if ids is None else ids for p, ids in zip(prompts, found, strict=True)]

    def _cut(self, ids: list[int]) -> list[int]:
        limit = self._max_prompt_tokens
        if limit is None or len(ids) <= limit:
            return ids
        return ids[: limit - len(self._suffix_ids)] + self._suffix_ids

    def extract_item_costs(self, items: list[Item], **kwargs: Any) -> list[int] | None:
        """Prompt tokens per item; tokenizing here, off the inference thread, fills the cache ``extract`` reads."""
        try:
            self._check_decision_loaded()
        except RuntimeError:
            return super().extract_item_costs(items, **kwargs)
        prompts: list[str | None] = []
        for item in items:
            try:
                prompts.append(self._render(self._raw_state(item)))
            except (InvalidInputError, InputTooLongError):
                prompts.append(None)
        encoded = iter(self._encode([p for p in prompts if p is not None]))
        return [MAX_ITEM_TOKENS * 4 if prompt is None else len(next(encoded)) for prompt in prompts]

    def _count_eager_forward(self, rows: Sequence[Sequence[int]]) -> None:
        self.eager_forwards += 1
        if self.eager_forwards == 1:
            logger.warning(
                "Label-token model '%s' ran %d rows eagerly: no CUDA graph fits them (longest %d tokens)."
                " Later eager forwards are counted, not logged",
                self._model_name_or_path,
                len(rows),
                max(map(len, rows)),
            )

    def label_logits(self, rows: Sequence[Sequence[int]], slots: Sequence[int] | None = None) -> torch.Tensor:
        """Label logits ``[len(rows), labels]`` for token rows, in forwards of at most ``max_forward_tokens``.

        Rows run longest first, so the longest recurrences start first in every forward. With ``slots`` (a LoRA slot,
        or -1 for the base model, per row) rows run by delta-rule length group, then slot, then longest first, and a
        label token that a row's adapter leaves out has logit -inf.
        """
        from sie_server.adapters._qwen3_5_fast import group_of

        self._check_decision_loaded()
        if not rows:
            return torch.empty(0, len(self._config.tokens))
        if slots is None:
            order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))
        else:
            order = sorted(range(len(rows)), key=lambda i: (-group_of(len(rows[i])), slots[i], -len(rows[i])))
        limit = min(self._max_forward_tokens, getattr(self._graphs, "largest", self._max_forward_tokens))
        out: list[torch.Tensor] = []
        chunk: list[Sequence[int]] = []
        owners: list[int] = []
        used = 0
        with torch.inference_mode():
            for i in [*order, None]:
                row = rows[i] if i is not None else None
                if i is not None and row is not None and (not chunk or used + len(row) <= limit):
                    chunk.append(row)
                    owners.append(i)
                    used += len(row)
                    continue
                adapters = None if slots is None else [slots[j] for j in owners]
                logits = None
                if self._graphs is not None:
                    with self._graph_lock:
                        logits = self._graphs.run(chunk, adapters)
                        logits = logits.clone() if logits is not None else None
                if logits is None:
                    with self._launch_lock:
                        if self._graphs is not None:
                            self._count_eager_forward(chunk)
                        logits = self._engine.run_exact(chunk, adapters)
                out.append(logits)
                chunk, owners, used = ([row], [i], len(row)) if row is not None and i is not None else ([], [], 0)
            logits = torch.cat(out)
            inverse = torch.empty(len(order), dtype=torch.long)
            inverse[torch.tensor(order, dtype=torch.long)] = torch.arange(len(order))
            logits = logits[inverse.to(logits.device)]
            inactive = self._inactive
            if slots is not None and self._restricted and inactive is not None:
                logits.masked_fill_(inactive[torch.tensor(slots, device=inactive.device)], float("-inf"))
            return logits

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
        """Questions, token rows and per-item errors of one ``extract`` call with ``slot``, before any forward."""
        self._check_decision_loaded()
        questions = self._extract_questions(labels, output_schema, instruction, options)
        call = _Call(questions, len(items), labels, self._unrequested(labels, options, slot, scoring), scoring)
        unscored = self._unscored_segments(call.inactive, slot, scoring)
        segment_rows = scoring.segments or {}
        valid, prompts, segments = [], [], []
        for index, item in enumerate(items):
            try:
                segment = item_segment(item, scoring.segments)
                if segment in unscored:
                    raise InvalidInputError(_NONE_SCORED)
                prompts.append(self._render(self._raw_state(item)))
                valid.append(index)
                segments.append(0 if segment is None else segment_rows[segment])
            except InputTooLongError as exc:
                call.errors[index] = ExtractItemError(code=ErrorCode.INPUT_TOO_LONG.value, message=str(exc))
            except InvalidInputError as exc:
                call.errors[index] = ExtractItemError(code=ErrorCode.INVALID_INPUT.value, message=str(exc))
        for index, segment, ids in zip(valid, segments, self._encode(prompts), strict=True):
            if not ids:
                call.errors[index] = ExtractItemError(
                    code=ErrorCode.INVALID_INPUT.value, message="The rendered decision prompt is empty"
                )
            elif len(ids) > self._max_seq_length:
                call.errors[index] = ExtractItemError(
                    code=ErrorCode.INPUT_TOO_LONG.value, message=str(row_too_long(len(ids), self._max_seq_length))
                )
            else:
                call.rows.append(ids)
                call.owners.append(index)
                call.segments.append(segment)
        if labels is None and len(call.rows) < len(items):
            for index, error in enumerate(call.errors):
                if error is None:
                    continue
                answer = input_error_answer(error, items[index], scoring.segments, scoring.version)
                # Without a scoring config, only a refused segment needs more than the item error says.
                if scoring.version is not None or "param" in answer:
                    call.refusals[index] = answer
        return call

    def _answer_call(self, call: _Call, logits: torch.Tensor | None) -> ExtractOutput:
        data: list[dict[str, Any]] = [{} for _ in range(call.items)]
        counts = [0] * call.items
        if call.rows and logits is not None:
            scoring, version = call.scoring, call.scoring.version
            outside = None
            if scoring.outside is not None:
                outside = scoring.outside[torch.tensor(call.segments)]
                if not self._config.has_none:
                    logits = logits.float().cpu().masked_fill(outside, float("-inf"))
            probabilities = self._config.probabilities(logits, call.inactive, scoring.calibration, scoring.mode)
            if not bool(torch.isfinite(probabilities).all()):
                raise ValueError("Decision model returned an invalid probability distribution")
            columns = [self._config.names.index(question.source["name"]) for question in call.questions]
            values = probabilities[:, columns].cpu().tolist()
            if version is None:
                for index, ids, row in zip(call.owners, call.rows, values, strict=True):
                    counts[index] = len(ids)
                    data[index] = {
                        question.id: {"type": "noul", "noul": p, "answer": p > 0.5, "confidence": max(p, 1.0 - p)}
                        for question, p in zip(call.questions, row, strict=True)
                    }
            else:
                omitted = [[False] * len(columns)] * len(values) if outside is None else outside[:, columns].tolist()
                for index, ids, row, left_out in zip(call.owners, call.rows, values, omitted, strict=True):
                    counts[index] = len(ids)
                    data[index] = {
                        question.id: {"type": "not_applicable", "version": version}
                        if out
                        else {
                            "type": "noul",
                            "noul": p,
                            "answer": p > 0.5,
                            "confidence": max(p, 1.0 - p),
                            "version": version,
                        }
                        for question, p, out in zip(call.questions, row, left_out, strict=True)
                    }
        for index, answer in call.refusals.items():
            data[index] = {question.id: dict(answer) for question in call.questions}
        return ExtractOutput(
            entities=[[] for _ in range(call.items)],
            classifications=None if call.labels is None else classifications(data, call.labels, call.questions),
            data=data if call.labels is None else None,
            errors=list(call.errors),
            input_token_counts=counts,
        )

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
        """Score ``items`` with the adapter ``options["lora"]`` selects, held resident until the call returns."""
        _ = prepared_items
        with self._primed_lock:
            primed = self._primed.pop(id(items), None)
        if primed is not None and primed[0] is items:
            return primed[1]
        name, options = self._split_lora(options)
        with self._lease(name) as (slot, scoring):
            call = self._plan(items, labels, output_schema, instruction, options, slot, scoring)
            logits = None
            if call.rows:
                logits = self.label_logits(call.rows, None if slot is None else [slot] * len(call.rows))
            return self._answer_call(call, logits)


class _Call:
    """One ``extract`` call's questions, token rows (with the items they answer and their rows in the scoring's
    segments), per-item errors with the answers that report them, scoring, and the label tokens it leaves out of its
    softmax.
    """

    def __init__(
        self,
        questions: tuple[Question, ...],
        items: int,
        labels: list[str] | None,
        inactive: torch.Tensor | None,
        scoring: _Scoring,
    ) -> None:
        self.questions, self.items, self.labels, self.inactive = questions, items, labels, inactive
        self.scoring = scoring
        self.rows: list[list[int]] = []
        self.owners: list[int] = []
        self.segments: list[int] = []
        self.errors: list[ExtractItemError | None] = [None] * items
        self.refusals: dict[int, dict[str, Any]] = {}
