"""GLiClass zero-shot classification adapter.

Uses Knowledgator's GLiClass library for efficient zero-shot text classification.
GLiClass is inspired by GLiNER but optimized for classification tasks.
Up to 50x faster than cross-encoders with similar accuracy.

Performance note (Dec 2025):
    Benchmarked GLiClass library at 496 texts/sec vs NLI flash adapter at 494 texts/sec
    (100 texts, 5 labels). GLiClass is a single-pass architecture (not N×M expansion
    like NLI cross-encoders), so the gliclass library pipeline has minimal overhead.
    No separate "GLiClassFlashAdapter" is needed - the library is already efficient.

Scoring runs the gliclass model directly with the library's own prompt assembly
and tokenization, in the pipeline's sub-batches of eight rows, and applies the
pipeline's softmax or sigmoid. The scores equal the pipeline's, except that a
single-label request with one label gets that label's sigmoid (the multi-label
score) where the pipeline's softmax returns 1.0 for any text. The adapter skips
the pipeline's progress bar and its per-label reads from the device, and it
tokenizes each document once for its length checks and metering.

Request surface (all optional; a request that sets none of them scores exactly
like the pipeline call used before these fields existed):

- ``instruction``: task description passed to the model as the pipeline's ``prompt``.
- ``options.examples``: few-shot examples, ``[{"text": ..., "labels": [...]}]``.
- ``options.classification_type``: ``"single-label"`` or ``"multi-label"`` for
  this request, overriding the load-time default.
- ``options.label_groups``: named label groups, ``{"urgency": ["low", "high"],
  ...}``, used instead of ``labels``. ``data`` holds one answer per group.
- ``options.cuda_graphs``: only ``"off"``, which runs this request eagerly
  when the model was loaded with CUDA graphs. Graphs are enabled by the
  operator, at load, with ``adapter_options.loadtime.cuda_graphs``: ``"off"``
  (the default), ``"exact"`` or ``"bucketed"`` (see ``cuda_graphs.py``).
- ``options.group_encoding``: how label groups are encoded. ``"separate"`` (the
  default) encodes the document once per group, with only that group's labels.
  Each group scores like a request whose ``labels`` are that group's labels.
  The rows of a request share forward passes, and padding them together can
  move fp16 probabilities by a few thousandths. ``"joint"`` encodes every
  group's labels, as ``group.label``, next to one copy of the document, and
  normalizes single-label scores within each group.

Usage counts, for every encoded row, the document tokens plus the instruction
and example texts encoded with it. Label names are not counted. A separate-group
request encodes the document once per group, so it counts it once per group.

A document is cut, before anything tokenizes it, to whole words whose tokens
include every token the model reads (see ``_RequestTokens.visible``), so work
does not grow with text the model never sees. This relies on what fast
tokenizers guarantee: text is split into words at local boundaries, and each
word is tokenized on its own. Scores and usage are unchanged. The ``error``
overflow policy reports a lower bound on the length of a document it read
only in part. A document without a word boundary early enough is read whole,
tokenized once. In a separate-group request, the readable part may span at
most ``_MAX_ROW_CHARS_PER_TOKEN`` characters per token of the window, or
``_MAX_ITEM_ROW_CHARS`` divided by the number of groups when that is more; a
document needing more fails alone with ``INPUT_TOO_LONG``.
"""

from __future__ import annotations

import functools
import logging
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.auto.tokenization_auto import get_tokenizer_config

from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ERR_NOT_LOADED, ComputePrecision
from sie_server.adapters.base import released_bytes
from sie_server.adapters.errors import InputTooLongError
from sie_server.adapters.gliclass.cuda_graphs import (
    GRAPH_MODES,
    CudaGraphRunner,
    GraphMode,
    segment_ids,
    unsupported_reason,
)
from sie_server.adapters.gliclass.modernbert_flash import ModernBertFlashEncoder
from sie_server.adapters.gliclass.modernbert_flash import unsupported_reason as flash_unsupported_reason
from sie_server.core.extract_cost import MAX_EXTRACT_LABELS
from sie_server.core.inference_output import ExtractItemError, ExtractOutput
from sie_server.core.oom import is_oom_error
from sie_server.types.inputs import InvalidInputError
from sie_server.types.overflow_policy import DEFAULT_OVERFLOW_POLICY, OverflowPolicy
from sie_server.types.responses import Classification, ErrorCode

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase  # ty:ignore[unresolved-import]

    from sie_server.types.inputs import Item

logger = logging.getLogger(__name__)

_ERR_REQUIRES_LABELS = "Zero-shot classification requires labels parameter."
_ERR_INPUT_TOO_LONG = (
    "Input overflowed the gliclass model's max sequence length (the label/text "
    "window could not fit after truncation). Reduce the number of labels or the "
    "input length, or split into chunks."
)
# Captures the index and size from the torch IndexError shape "index N is out of
# bounds for dimension D with size M". The dispatch below only treats it as an
# overflow when N == M (the off-by-one / exhausted-dimension shape); a generic
# out-of-range bug (N > M) keeps propagating. Anchored to the "out of bounds for
# dimension" shape so an unrelated IndexError such as "list index out of range"
# never matches at all.
_INDEX_OOB_RE = re.compile(r"index (\d+) is out of bounds for dimension \d+ with size (\d+)")
ClassificationType = Literal["single-label", "multi-label"]
GroupEncoding = Literal["separate", "joint"]
_DEFAULT_GROUP_ENCODING: GroupEncoding = "separate"
# gliclass joins a label group and its labels with this separator (the
# pipeline's default ``label_separator``); the model sees "urgency.high".
_LABEL_GROUP_SEPARATOR = "."
# ``ZeroShotClassificationPipeline.__call__`` default: rows per forward pass.
# The flat path keeps it so that items share padding exactly as before.
_PIPELINE_BATCH_SIZE = 8
# Separate group encoding runs one row of up to the model window per (item,
# group). An item may occupy at most this many row tokens: 64 groups at a
# 512-token window, 32 at 1024.
_MAX_ITEM_ROW_TOKENS = 32_768
_MAX_LABEL_GROUPS = 64
_MAX_EXAMPLES = 32
_EXAMPLE_KEYS = frozenset({"text", "labels"})
_DEFAULT_MULTI_LABEL_THRESHOLD = 0.5
# Free-form request text is fused into every item's input, so it is capped
# before any tokenization. The model window (512-1024 tokens) holds far less.
_MAX_INSTRUCTION_CHARS = 2048
_MAX_EXAMPLE_TEXT_CHARS = 2048
_MAX_CONTEXT_CHARS = 8192
# Used when the tokenizer's vocabulary cannot be inspected.
_DEFAULT_MAX_TOKEN_CHARS = 32
# Label names are natural language. Some vocabularies hold long whitespace or
# symbol-run tokens (hundreds of characters), but no label prompt averages more
# than this many characters per token.
_MAX_LABEL_CHARS_PER_TOKEN = 16
# Items whose estimated fit is this close to the window edge get an exact check
# on the fused encoding: tokenizing the document alone can differ by a token
# or two from tokenizing it next to the label prompt.
_FIT_MARGIN_TOKENS = 8
# A document is cut to the part the model reads before anything else tokenizes
# it. The first cut tries this many characters per token the model can read...
_PREFIX_CHARS_PER_TOKEN = 8
# ...and is kept when its whole words hold this many tokens past that part.
_PREFIX_SLACK_TOKENS = 32
# The search for a cut doubles up to this many characters per readable token.
# Prose averages 4 to 5; text laid out with whitespace runs, which DeBERTa
# tokenizers read as nothing, reaches about 40 (fixed-width logs, PDF layout).
_MAX_ROW_CHARS_PER_TOKEN = 64
# Separate group encoding tokenizes a document's readable part once per group.
# A row may read up to ``_MAX_ROW_CHARS_PER_TOKEN`` characters per token of the
# window, or this per-item budget shared by the groups when that is more.
_MAX_ITEM_ROW_CHARS = _MAX_ITEM_ROW_TOKENS * _MAX_LABEL_CHARS_PER_TOKEN
_ERR_ITEM_LABELS_TRUNCATED = (
    "The document pushes the labels out of the gliclass model's max sequence length. "
    "Shorten the document, or send options.overflow_policy='truncate_text'."
)
# Models that read the labels first (``prompt_first``) cut the document to the
# room the label prompt and instruction leave. Under the default overflow
# policy an item is refused unless that room holds at least this many tokens,
# rather than scored without its document. The room is counted on the parts
# tokenized apart; a token or two can merge where the instruction meets the
# document, so the floor is the fit check's margin rather than one token.
_MIN_DOCUMENT_TOKENS = _FIT_MARGIN_TOKENS
_ERR_ITEM_NO_ROOM_FOR_DOCUMENT = (
    "The labels leave no room for the document in the gliclass model's max sequence length, "
    "so the model would not read it. Send fewer or shorter labels."
)
_ERR_ITEM_DOCUMENT_TOO_LONG = (
    "The document does not fit whole in the gliclass model's max sequence length next to the labels "
    "({observed} tokens, at most {limit}), and options.overflow_policy is 'error'. Shorten the document, "
    "or send options.overflow_policy='truncate_text'."
)
_ERR_ITEM_DOCUMENT_TOO_SPARSE = (
    "The part of the document the gliclass model reads spans more than {limit} characters, too many to "
    "encode once per label group. Shorten the document, send fewer groups, or send "
    "options.group_encoding='joint'."
)


@dataclass(frozen=True)
class _RequestLayout:
    """Token layout shared by every item of a request, tokenized once.

    ``window`` is the number of non-special tokens the model keeps. The label
    prompt (markers, label names, separator) is ``label_tokens`` long and its
    last marker sits at ``last_marker``. ``context_tokens`` counts the
    billable instruction and example texts. ``overhead_tokens`` is everything
    a row encodes besides its document and special tokens: the label prompt,
    the instruction and the formatted examples. ``document_room`` is the most
    document tokens the model reads: the window for a model that reads the
    document first, and for one that reads the labels first the window minus
    the label prompt and instruction that precede the document.
    """

    prompt_first: bool
    window: int
    label_tokens: int
    last_marker: int
    context_tokens: int
    overhead_tokens: int
    document_room: int


@dataclass
class _Context:
    """One (labels, instruction, examples) context of a request, tokenized once.

    ``parts`` holds the token ids of the label prompt, the instruction, each
    example text and the formatted examples; it stays empty for models
    without in-sequence label markers. ``overflow_tokens`` is the length of
    the pipeline input with an empty document. The layout is evaluated from
    ``parts`` when a request first needs it, so errors keep their order.
    """

    parts: list[list[int]] | None = None
    overflow_tokens: int | None = None
    layout: _RequestLayout | None = None
    has_layout: bool = False


class _RequestTokens:
    """What one adapter call tokenizes, each distinct text at most once.

    ``visible`` cuts a document to the prefix the model can read, so nothing
    downstream tokenizes more of it. ``full`` returns every token of a text
    (the overflow policies need them all). ``cut`` returns ids truncated the
    way the tokenizer truncates to a fixed length, sliced from what is already
    tokenized. ``contexts`` holds the label contexts. The server can batch
    requests with the same labels and options into one call, and they share
    this; nothing carries over to the next call.
    """

    def __init__(self, tokenizer: Any, visible_tokens: int | None = None) -> None:
        self._tokenizer = tokenizer
        # Tokens the model can read of a document: its window plus the fit
        # check's margin. None when unknown, and then documents are not cut.
        self.visible_tokens = visible_tokens
        self._full: dict[str, list[int]] = {}
        self._cut: dict[str, tuple[list[int], int]] = {}
        self._prefixes: dict[str, str | None] = {}
        # Prefixes cut from longer documents.
        self.shortened: set[str] = set()
        self.contexts: dict[tuple[Any, ...], _Context] = {}
        # Token ids of context strings: label prompts, instructions, examples.
        self.context_ids: dict[str, list[int]] = {}

    def visible(self, text: str, char_limit: int | None = None) -> str | None:
        """``text`` cut to the prefix the model can read; None when that part exceeds ``char_limit`` characters.

        The model reads at most ``visible_tokens`` tokens of a document, so
        any prefix whose first ``visible_tokens`` tokens are the document's
        own gives the model the same input. Fast tokenizers split text into
        words (pre-tokens) at local boundaries and tokenize each word on its
        own, so a prefix that ends where a word ends has the document's
        tokens for every word in it. The cut drops the last, possibly
        truncated, word of a stretch of the document and is kept when the
        remaining whole words hold ``_PREFIX_SLACK_TOKENS`` more tokens than
        the model reads, and their first tokens also match a stretch twice as
        long. A single word can re-tokenize anywhere when it is cut: a
        Unigram tokenizer segments a run of one repeated character by the
        run's length. So a document with no word boundary early enough (text
        written without spaces, a long run of one character) is not cut.

        The search doubles the stretch up to ``char_limit`` characters, or
        ``_MAX_ROW_CHARS_PER_TOKEN`` per readable token without one. A
        document it cannot cut is then read whole: refused when it exceeds
        ``char_limit``, and otherwise tokenized once, keeping only the tokens
        anything reads.
        """
        if text not in self._prefixes:
            self._prefixes[text] = self._find_prefix(text, char_limit)
        return self._prefixes[text]

    def _find_prefix(self, text: str, char_limit: int | None) -> str | None:
        need = self.visible_tokens
        if need is None or getattr(self._tokenizer, "truncation_side", "right") != "right":
            return text if char_limit is None or len(text) <= char_limit else None
        limit = char_limit if char_limit is not None else _MAX_ROW_CHARS_PER_TOKEN * need
        size = need * _PREFIX_CHARS_PER_TOKEN
        if size >= len(text):
            return text if len(text) <= limit else None
        while True:
            size = min(size, limit, len(text))
            words = self._whole_words(text[:size])
            if words is not None and words[1] >= need + _PREFIX_SLACK_TOKENS:
                prefix = words[0]
                prefix_ids, longer = self._tokenizer([prefix, text[: 2 * size]], add_special_tokens=False)["input_ids"]
                if prefix_ids[:need] == longer[:need]:
                    self._full[prefix] = prefix_ids
                    self.shortened.add(prefix)
                    return prefix
            if size >= limit or size >= len(text):
                break
            size *= 2
        if char_limit is not None and len(text) > char_limit:
            return None
        self._keep_readable(text)
        return text

    def _whole_words(self, head: str) -> tuple[str, int] | None:
        """``head`` without its last word, and how many tokens that leaves; None when unknown."""
        try:
            encoded = self._tokenizer(
                [head], add_special_tokens=False, return_offsets_mapping=True, return_attention_mask=False
            )
            words = encoded.word_ids(0)
            offsets = encoded["offset_mapping"][0]
        except Exception:  # noqa: BLE001 -- a tokenizer without word alignment is simply not cut
            return None
        last = next((word for word in reversed(words) if word is not None), None)
        if last is None:
            return None
        first_of_last = words.index(last)
        return head[: offsets[first_of_last][0]], first_of_last

    def _keep_readable(self, text: str) -> None:
        """Tokenize a document that is read whole, once, keeping only the tokens anything reads."""
        store = (self.visible_tokens or 0) + _PREFIX_SLACK_TOKENS
        ids = self._tokenizer([text], add_special_tokens=False, truncation=True, max_length=store)["input_ids"][0]
        self._full[text] = ids
        if len(ids) >= store:
            self.shortened.add(text)

    def full(self, texts: list[str]) -> list[list[int]]:
        missing = [text for text in dict.fromkeys(texts) if text not in self._full]
        if missing:
            encoded = self._tokenizer(missing, add_special_tokens=False)["input_ids"]
            self._full.update(zip(missing, encoded, strict=True))
        return [self._full[text] for text in texts]

    def cut(self, texts: list[str], length: int) -> list[list[int]]:
        # Truncate once to the longest length a call asks for, then slice.
        store = max(length, self.visible_tokens or 0)
        missing = [
            text
            for text in dict.fromkeys(texts)
            if text not in self._full and (text not in self._cut or self._cut[text][1] < length)
        ]
        if missing:
            encoded = self._tokenizer(missing, add_special_tokens=False, truncation=True, max_length=store)
            for text, ids in zip(missing, encoded["input_ids"], strict=True):
                self._cut[text] = (ids, store)
        left = getattr(self._tokenizer, "truncation_side", "right") == "left"
        cut_ids: list[list[int]] = []
        for text in texts:
            ids = self._full[text] if text in self._full else self._cut[text][0]
            cut_ids.append(ids[len(ids) - length :] if left and len(ids) > length else ids[:length])
        return cut_ids


def _row_char_limit(group_count: int, window: int | None) -> int:
    """Characters of a document's readable part one separate-group row may tokenize.

    ``_MAX_ROW_CHARS_PER_TOKEN`` per token of the model window (32,768 at 512
    tokens), or the per-item budget divided among the groups when that is more.
    """
    per_row = _MAX_ROW_CHARS_PER_TOKEN * window if window else 0
    return max(1, per_row, _MAX_ITEM_ROW_CHARS // max(1, group_count))


def _choice_confidence(probabilities: list[float]) -> float:
    """``1 - H(p) / log(k)``: 1.0 for a certain answer, 0.0 for a uniform one."""
    if len(probabilities) < 2:
        return 1.0
    entropy = -sum(p * math.log(p) for p in probabilities if p > 0.0)
    return min(1.0, max(0.0, 1.0 - entropy / math.log(len(probabilities))))


def _pipeline_context(prompt: str | None, examples: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Pipeline keyword arguments for the fields a request actually set.

    Leaving unset fields out keeps a request without them on exactly the
    pipeline input the adapter has always built.
    """
    context: dict[str, Any] = {}
    if prompt is not None:
        context["prompt"] = prompt
    if examples is not None:
        context["examples"] = examples
    return context


def _longest_token_chars(tokenizer: Any) -> int:
    """Length in characters of the longest entry in the tokenizer's vocabulary."""
    try:
        return max(len(token) for token in tokenizer.get_vocab())
    except Exception:  # noqa: BLE001 -- fall back to a generous default
        return _DEFAULT_MAX_TOKEN_CHARS


def _string_list(value: Any) -> list[str] | None:
    """Return ``value`` as a list of strings, or None when it is not one."""
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return cast("list[str]", value)
    return None


@contextmanager
def _overflow_errors_as_input_too_long() -> Iterator[None]:
    """Report the known gliclass overflow crash signatures as ``InputTooLongError``.

    Inputs past the model's position capacity used to crash inside the
    gliclass pipeline with empty intermediate tensors. The match is specific,
    so unrelated errors keep propagating. Caught signatures:

    - RuntimeError "argmax(): ... numel() == 0": argmax on an empty tensor.
    - IndexError "index N is out of bounds for dimension D with size N"
      (index == size: an exhausted dimension), both the empty-tensor case
      (index 0 / size 0) and a label window that shrank under truncation
      (e.g. index 79 / size 79). A generic out-of-range bug (index > size,
      e.g. index 5 / size 3) is not this and propagates.
    """
    try:
        yield
    except (RuntimeError, IndexError) as exc:
        msg = str(exc)
        if isinstance(exc, RuntimeError) and "numel() == 0" in msg and "argmax" in msg:
            raise InputTooLongError(_ERR_INPUT_TOO_LONG) from exc
        oob = _INDEX_OOB_RE.search(msg)
        if isinstance(exc, IndexError) and oob is not None and oob.group(1) == oob.group(2):
            raise InputTooLongError(_ERR_INPUT_TOO_LONG) from exc
        raise


def _restore_modernbert_rope_fields(encoder_config: Any) -> bool:
    """Carry a transformers-5 ModernBERT RoPE config over to transformers 4.

    transformers 5 saves ModernBERT RoPE bases per layer type in
    ``rope_parameters`` and no longer writes ``global_rope_theta`` or
    ``local_rope_theta``. transformers 4 reads only the latter, so a checkpoint
    saved with 5 would silently run its sliding-window layers with the 4.x
    default base of 10000. Returns True when the config was changed.
    """
    rope_parameters = getattr(encoder_config, "rope_parameters", None)
    if (
        getattr(encoder_config, "model_type", None) != "modernbert"
        or not isinstance(rope_parameters, dict)
        or not hasattr(encoder_config, "local_rope_theta")  # transformers 5 has no legacy fields
    ):
        return False
    fields = {"full_attention": "global_rope_theta", "sliding_attention": "local_rope_theta"}
    if not set(rope_parameters) <= set(fields):
        raise ValueError(
            f"ModernBERT rope_parameters keys {sorted(rope_parameters)} are not supported by transformers 4"
        )
    for layer_type, field in fields.items():
        params = rope_parameters.get(layer_type)
        if params is None:
            continue
        if params.get("rope_type", "default") != "default" or "rope_theta" not in params:
            raise ValueError(f"ModernBERT {layer_type} RoPE parameters {params!r} are not supported by transformers 4")
        setattr(encoder_config, field, float(params["rope_theta"]))
    layer_types = getattr(encoder_config, "layer_types", None)
    if layer_types is not None:
        every = encoder_config.global_attn_every_n_layers
        expected = [
            "full_attention" if index % every == 0 else "sliding_attention" for index in range(len(layer_types))
        ]
        if list(layer_types) != expected:
            raise ValueError(
                "ModernBERT layer_types do not follow global_attn_every_n_layers; transformers 4 cannot load them"
            )
    return True


class GLiClassAdapter(BaseAdapter):
    """Adapter for GLiClass zero-shot classification models.

    Runs gliclass models with the library's input format. Works with models
    like knowledgator/gliclass-base-v1.0.

    GLiClass performs classification in a single forward pass (not NLI-based),
    making it much faster than cross-encoder approaches.
    """

    spec: ClassVar[AdapterSpec] = AdapterSpec(
        inputs=("text",),
        outputs=("json",),
        unload_fields=("_pipe", "_tokenizer", "_graphs", "_flash"),
    )

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        classification_type: ClassificationType = "single-label",
        threshold: float = 0.0,
        max_seq_length: int | None = None,
        compute_precision: ComputePrecision = "float16",
        revision: str | None = None,
        cuda_graphs: str | bool = "off",
        modernbert_flash: bool | str = False,
        **kwargs: Any,
    ) -> None:
        """Initialize GLiClass adapter.

        Args:
            model_name_or_path: HuggingFace model ID or local path.
            classification_type: "single-label" for mutually exclusive classes,
                "multi-label" for multiple classes per text. Callers can
                override it per request via
                ``options={"classification_type": ...}``.
            threshold: Default server-side post-filter threshold (0-1). Defaults
                to 0.0 so all requested labels are returned with their scores.
                Callers can override per-request via ``options={"threshold": ...}``.
            max_seq_length: Maximum input sequence length in tokens. Used to bound
                tokenization so inputs cannot exceed the model's
                position-embedding capacity.
            compute_precision: Precision for inference (float16, float32, bfloat16).
            revision: Optional HuggingFace revision/branch/commit SHA to pin when
                loading model artifacts.
            cuda_graphs: "off" (the default), "exact" or "bucketed": whether a
                DeBERTa-based model on CUDA replays its forwards as CUDA graphs
                (see ``cuda_graphs.py``). An operator setting: a request can
                only opt out, with ``options={"cuda_graphs": "off"}``. YAML
                reads an unquoted ``off`` as ``False``, which also means off.
            modernbert_flash: Whether a model with a ModernBERT or mmBERT
                encoder runs it through the packed flash-attention layer
                stack on CUDA (see ``modernbert_flash.py``): ``true`` for
                every request, ``"single-label"`` for single-label requests
                only (multi-label requests run the gliclass forward), or
                ``false``. Other models and devices run as before. An
                operator setting.
            **kwargs: Additional arguments (ignored for compatibility).

        Raises:
            ValueError: If ``cuda_graphs`` is not one of the three modes, or
                ``modernbert_flash`` is not true, false or "single-label".
        """
        self._model_name_or_path = str(model_name_or_path)
        self._classification_type = self._validate_classification_type(classification_type)
        self._threshold = threshold
        self._max_seq_length = max_seq_length
        self._compute_precision = compute_precision
        self._revision = revision
        if cuda_graphs is False:  # an unquoted YAML ``off``
            cuda_graphs = "off"
        if not isinstance(cuda_graphs, str) or cuda_graphs not in GRAPH_MODES:
            msg = f"GLiClass cuda_graphs must be 'off', 'exact' or 'bucketed', got {cuda_graphs!r}"
            raise ValueError(msg)
        self._cuda_graphs = cast("GraphMode", cuda_graphs)
        if not isinstance(modernbert_flash, bool) and modernbert_flash != "single-label":
            msg = f"GLiClass modernbert_flash must be true, false or 'single-label', got {modernbert_flash!r}"
            raise ValueError(msg)
        self._modernbert_flash = modernbert_flash
        # The classification types whose requests may use the flash encoder.
        self._flash_types: frozenset[ClassificationType] = (
            frozenset({"single-label", "multi-label"})
            if modernbert_flash is True
            else frozenset({"single-label"})
            if modernbert_flash == "single-label"
            else frozenset()
        )

        # The gliclass pipe for the model's architecture: it assembles and
        # tokenizes model inputs and holds the model.
        self._pipe: Any | None = None
        # Records and replays forwards as CUDA graphs, when the operator
        # enabled them and the model and device support them.
        self._graphs: CudaGraphRunner | None = None
        # Runs a ModernBERT encoder on packed rows with flash attention, when
        # the operator enabled it and the model and device support it.
        self._flash: ModernBertFlashEncoder | None = None
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._special_count: int = 0
        self._max_token_chars: int = _DEFAULT_MAX_TOKEN_CHARS
        self._device: str | None = None

    def load(self, device: str) -> None:
        """Load model onto specified device.

        Args:
            device: Target device (cuda:0, cuda:1, cpu, mps).
        """
        from gliclass import (  # ty:ignore[unresolved-import]
            GLiClassModel,
            GLiClassModelConfig,
            ZeroShotClassificationPipeline,
        )

        self._device = device

        # Determine torch dtype
        if device == "cpu":
            torch_dtype = torch.float32
        elif self._compute_precision == "bfloat16":
            torch_dtype = torch.bfloat16
        elif self._compute_precision == "float16":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        # Load model and tokenizer
        shared_kwargs: dict[str, Any] = {}
        if self._revision is not None:
            shared_kwargs["revision"] = self._revision
        install_transformers_security_fixes()
        # The bundled gliclass library drops the calibration head's weights and
        # returns the raw scores, which differ from the ones the model reports.
        # Read before the config is built, which fails for an encoder that this
        # transformers version does not know.
        config_dict, _ = GLiClassModelConfig.get_config_dict(self._model_name_or_path, **shared_kwargs)
        if config_dict.get("use_calibrator"):
            raise ValueError(
                f"{self._model_name_or_path} has a calibration head (use_calibrator: true in its config.json), "
                "which this version of SIE does not apply, so its scores would be uncalibrated. "
                "To serve the raw scores, load a copy of the checkpoint with use_calibrator: false"
            )
        config = GLiClassModelConfig.from_pretrained(self._model_name_or_path, **shared_kwargs)
        if _restore_modernbert_rope_fields(config.encoder_config):
            model = GLiClassModel.from_pretrained(self._model_name_or_path, config=config, **shared_kwargs)
        else:
            model = GLiClassModel.from_pretrained(self._model_name_or_path, **shared_kwargs)
        model = model.to(device, dtype=torch_dtype)
        tokenizer = self._load_tokenizer(shared_kwargs)

        # Bound the tokenizer's max length so any internal tokenization in the
        # gliclass library auto-truncates to the configured window.
        if self._max_seq_length is not None:
            tokenizer.model_max_length = self._max_seq_length

        # Pass max_length explicitly so the pipe's
        # ``tokenizer(..., truncation=True, max_length=self.max_length)`` calls
        # cap inputs at the configured window (``max_sequence_length``) rather
        # than the library default. The GLiClass encoders use relative (DeBERTa)
        # or rotary (ModernBERT) positions, so the window is the length the
        # model was trained on, not a position-table size. The classification
        # type only matters to the pipeline's own ``__call__``, which the
        # adapter does not use.
        pipeline_kwargs: dict[str, Any] = {
            "model": model,
            "tokenizer": tokenizer,
            "device": device,
            "classification_type": self._classification_type,
            "progress_bar": False,
        }
        if self._max_seq_length is not None:
            pipeline_kwargs["max_length"] = self._max_seq_length
        self._attach(ZeroShotClassificationPipeline(**pipeline_kwargs).pipe, tokenizer)

    def _attach(self, pipe: Any, tokenizer: PreTrainedTokenizerBase) -> None:
        """Use ``pipe`` (a gliclass pipe holding the model) and its tokenizer."""
        self._pipe = pipe
        self._tokenizer = tokenizer
        self._special_count = int(tokenizer.num_special_tokens_to_add(pair=False))
        self._max_token_chars = _longest_token_chars(tokenizer)
        model = getattr(pipe, "model", None)
        if model is not None and getattr(getattr(model, "config", None), "use_segment_embeddings", False):
            # See ``segment_ids`` for why the library's own ids are replaced.
            model.model._create_segment_ids = functools.partial(segment_ids, config=model.config)
        self._graphs = self._graph_runner(pipe, tokenizer)
        self._flash = self._flash_encoder(pipe)

    def _load_tokenizer(self, shared_kwargs: dict[str, Any]) -> PreTrainedTokenizerBase:
        # transformers 5 saves ``extra_special_tokens`` as a list, which
        # transformers 4 cannot read; it is passed as the equivalent mapping.
        overrides: dict[str, Any] = {}
        extra = get_tokenizer_config(self._model_name_or_path, **shared_kwargs).get("extra_special_tokens")
        if isinstance(extra, list):
            overrides["extra_special_tokens"] = {f"extra_{i}": token for i, token in enumerate(extra)}
        try:
            return AutoTokenizer.from_pretrained(self._model_name_or_path, **shared_kwargs, **overrides)
        except ValueError as exc:
            # Checkpoints saved with transformers 5 record the generic fast
            # tokenizer as "TokenizersBackend", a class transformers 4 lacks.
            # Their tokenizer.json loads unchanged as a PreTrainedTokenizerFast.
            if "TokenizersBackend" not in str(exc):
                raise
            return PreTrainedTokenizerFast.from_pretrained(self._model_name_or_path, **shared_kwargs, **overrides)

    def _require_pipe(self) -> Any:
        if self._pipe is None:
            raise RuntimeError(ERR_NOT_LOADED)
        return self._pipe

    def _window(self) -> int | None:
        """The model's max sequence length in tokens, special tokens included."""
        window = self._max_seq_length or getattr(self._pipe, "max_length", None)
        return window if isinstance(window, int) else None

    def _visible_tokens(self) -> int | None:
        """Most tokens of a document anything reads: the model window plus the fit check's margin.

        None without a configured max sequence length: metering then counts
        every token of a document, so documents are not cut.
        """
        max_length = getattr(self._pipe, "max_length", None)
        if self._max_seq_length is None or not isinstance(max_length, int):
            return None
        return max(1, max_length - self._special_count + _FIT_MARGIN_TOKENS)

    def _extract_text(self, item: Item) -> str:
        if not item.text:
            msg = "Item must have text for classification"
            raise InvalidInputError(msg)
        return item.text

    def _apply_overflow_policy(
        self,
        texts: list[str],
        labels: list[str],
        policy: OverflowPolicy = DEFAULT_OVERFLOW_POLICY,
        *,
        prompt: str | None = None,
        examples: list[dict[str, Any]] | None = None,
        tokens: _RequestTokens | None = None,
    ) -> tuple[list[str], list[str | None]]:
        """Enforce overflow_policy by pre-tokenizing text and label_prompt separately.

        The model sees ``observed = text_tokens + label_prompt_tokens +
        special_count``, where ``special_count`` is the BERT-style
        ``[CLS]``/``[SEP]`` wrap (2 for all current gliclass models). We
        recover the same total without running the model by tokenizing each
        part with ``add_special_tokens=False``. The label prompt includes the
        task prompt and few-shot examples when the request sets them, so
        ``truncate_text`` shortens only the document.

        On overflow:
        - ``default`` returns texts unchanged (upstream as-is — may crash inside
          the model; ``_overflow_errors_as_input_too_long`` in ``extract`` is
          the defense-in-depth backstop).
        - ``error`` fails each item whose document does not fit whole with an
          ``INPUT_TOO_LONG`` message; the other items run. One call can hold
          several callers' requests with the same labels and options, so one
          document never fails another caller's items, and no message names
          an item index.
        - ``truncate_text`` slices text to
          ``budget = max_sequence_length - label_prompt_tokens - special_count``.

        Under ``truncate_text`` and ``error``, ``label_prompt`` alone exceeding
        the cap always raises: every request in the call shares the labels.

        Returns the texts to encode and, per text, why it fails (or None).
        """
        failures: list[str | None] = [None] * len(texts)
        if policy == "default":
            return texts, failures

        if self._pipe is None or self._tokenizer is None or self._max_seq_length is None:
            raise RuntimeError(ERR_NOT_LOADED)

        tokens = tokens or _RequestTokens(self._tokenizer)
        label_prompt_tokens = self._overflow_label_tokens(labels, prompt, examples, tokens)
        overhead = label_prompt_tokens + self._special_count
        budget = self._max_seq_length - overhead

        if budget <= 0:
            raise InputTooLongError(
                f"label_prompt ({label_prompt_tokens} tokens) + special ({self._special_count}) "
                f"exceeds max_sequence_length ({self._max_seq_length}); reduce the number or length of labels"
            )

        new_texts: list[str] = []
        for i, (text, text_ids) in enumerate(zip(texts, tokens.full(texts), strict=True)):
            text_tokens = len(text_ids)
            observed = text_tokens + overhead
            if observed <= self._max_seq_length:
                new_texts.append(text)
                continue
            if policy == "error":
                if text in tokens.shortened and tokens.visible_tokens is not None:
                    # Only a prefix of this document was tokenized.
                    observed_count = f"at least {tokens.visible_tokens + overhead}"
                else:
                    observed_count = str(observed)
                failures[i] = _ERR_ITEM_DOCUMENT_TOO_LONG.format(observed=observed_count, limit=self._max_seq_length)
                new_texts.append(text)
                continue
            new_texts.append(self._tokenizer.decode(text_ids[:budget], skip_special_tokens=True))
        return new_texts, failures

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
        """Classify texts with zero-shot labels.

        Returns scores for *every* requested label (sorted by score descending).
        If callers pass ``options={"threshold": <float>}``, labels scoring below
        that threshold are filtered out server-side before returning.

        Args:
            items: List of items to classify (must have text).
            labels: Classification labels (e.g., ["positive", "negative", "neutral"]).
                Required unless ``options["label_groups"]`` is set.
            output_schema: Unused (included for interface compatibility).
            instruction: Optional task description, passed to the model as the
                gliclass pipeline's ``prompt``.
            options: Adapter options to override model config defaults.
                Supported: ``threshold`` (float), ``classification_type``
                ("single-label" or "multi-label"), ``examples`` (few-shot
                ``[{"text": str, "labels": [str, ...]}]``), ``label_groups``
                (``{group: [label, ...]}``, used instead of ``labels``),
                ``group_encoding`` ("separate" or "joint"), ``cuda_graphs``
                (only "off", to run eagerly) and ``overflow_policy``.

        Returns:
            ExtractOutput where ``classifications[i]`` is the list of
            ``Classification(label, score)`` for ``items[i]``, sorted by score
            descending. With ``label_groups``, labels read ``"group.label"``
            and ``data[i]`` maps each group to its answer: ``{"type":
            "choice", "choice", "probabilities", "confidence"}`` for
            single-label groups, ``{"labels", "probabilities"}`` for
            multi-label ones. Probabilities are never threshold-filtered.

        Raises:
            RuntimeError: If model not loaded.
            InvalidInputError: If labels are missing or options are malformed.
            InputTooLongError: If the labels do not fit in the model window.
            ValueError: If items lack text or the model returns invalid scores.
        """
        self._require_pipe()

        opts = options or {}
        label_groups = self._validate_label_groups(opts.get("label_groups"))
        group_encoding = self._validate_group_encoding(opts, label_groups)
        classification_type = self._validate_classification_type(
            opts.get("classification_type", self._classification_type)
        )
        if label_groups is None:
            normalized_labels = self._validate_labels(labels)
        elif labels:
            raise InvalidInputError("GLiClass accepts either labels or options.label_groups, not both")
        else:
            normalized_labels = self._flatten_label_groups(label_groups, classification_type)
        if label_groups is not None and group_encoding == "separate":
            self._check_group_count(label_groups)
            for _, group_labels in label_groups:
                self._check_label_size(group_labels)
        else:
            self._check_label_size(normalized_labels)
        prompt = self._validate_instruction(instruction)
        examples = self._validate_examples(opts.get("examples"), normalized_labels, label_groups)
        self._check_context_size(prompt, examples)

        # Extract texts from all items (batch processing)
        texts = [self._extract_text(item) for item in items]

        # Get options with fallback to model defaults. The threshold is applied
        # server-side as a post-filter so every label's score is computed
        # regardless of caller preferences.
        effective_threshold = self._validate_threshold(opts.get("threshold", self._threshold))

        overflow_policy = opts.get("overflow_policy", DEFAULT_OVERFLOW_POLICY)
        graphs = self._request_cuda_graphs(opts)
        flash = classification_type in self._flash_types
        tokens = _RequestTokens(self._tokenizer, self._visible_tokens())

        if label_groups is not None and group_encoding == "separate":
            char_limit = _row_char_limit(len(label_groups), self._window())
            return self._extract_separate(
                [tokens.visible(text, char_limit) for text in texts],
                label_groups,
                classification_type=classification_type,
                prompt=prompt,
                examples=examples,
                threshold=effective_threshold,
                overflow_policy=overflow_policy,
                tokens=tokens,
                graphs=graphs,
                flash=flash,
            )

        texts = [tokens.visible(text) or text for text in texts]
        texts, overflows = self._apply_overflow_policy(
            texts, normalized_labels, overflow_policy, prompt=prompt, examples=examples, tokens=tokens
        )
        layout = self._request_layout(normalized_labels, prompt, examples, tokens)
        failures = self._item_failures(
            texts, layout, normalized_labels, prompt, examples, tokens=tokens, overflow_policy=overflow_policy
        )
        failures = [overflow or failure for overflow, failure in zip(overflows, failures, strict=True)]
        fits = [failure is None for failure in failures]
        input_token_counts = self._input_token_counts(texts, prompt, examples, layout, fits, tokens=tokens)
        errors = self._item_errors(failures)
        kept = [index for index, ok in enumerate(fits) if ok]
        kept_texts = [texts[index] for index in kept]

        if label_groups is not None:
            rows = (
                self._joint_scores(
                    kept_texts,
                    label_groups,
                    normalized_labels,
                    classification_type,
                    prompt,
                    examples,
                    graphs=graphs,
                    flash=flash,
                )
                if kept_texts
                else []
            )
            return self._grouped_output(
                rows,
                label_groups,
                classification_type=classification_type,
                threshold=effective_threshold,
                kept=kept,
                item_count=len(items),
                errors=errors,
                input_token_counts=input_token_counts,
            )

        if not kept_texts:
            return ExtractOutput(
                entities=[[] for _ in items],
                classifications=[[] for _ in items],
                errors=errors,
                input_token_counts=input_token_counts,
            )

        with _overflow_errors_as_input_too_long():
            batch_scores = self._score_rows(
                kept_texts,
                normalized_labels,
                classification_type=classification_type,
                prompt=prompt,
                examples=examples,
                graphs=graphs,
                flash=flash,
            )

        all_classifications: list[list[Classification]] = [[] for _ in items]
        for index, scores in zip(kept, batch_scores, strict=True):
            classifications: list[Classification] = [
                Classification(label=label, score=self._validate_score(score))
                for label, score in zip(normalized_labels, scores, strict=True)
            ]

            # Server-side post-filter when the caller explicitly requested one.
            if effective_threshold > 0.0:
                classifications = [c for c in classifications if c["score"] >= effective_threshold]

            # Sort by score descending
            classifications.sort(key=lambda x: x["score"], reverse=True)

            all_classifications[index] = classifications

        return ExtractOutput(
            entities=[[] for _ in items],
            classifications=all_classifications,
            errors=errors,
            input_token_counts=input_token_counts,
        )

    def extract_item_costs(
        self,
        items: list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> list[int] | None:
        """Batching cost per item: the characters of every row it encodes.

        Separate label groups encode each document once per group, next to
        that group's labels and the request's instruction and examples, so
        the default per-item character count would undercount such a request
        by its group count. Other requests keep the default (None). This runs
        before batching and before validation, so it walks at most
        ``MAX_EXTRACT_LABELS`` labels and ``_MAX_EXAMPLES`` examples.
        Best-effort: never raises; malformed requests fail in ``extract``.
        """
        _ = labels, output_schema
        try:
            opts = options or {}
            groups = opts.get("label_groups")
            if not isinstance(groups, dict) or not groups or len(groups) > _MAX_LABEL_GROUPS:
                return None
            if self._requested_group_encoding(opts) != "separate":
                return None
            group_labels = (label for values in groups.values() if isinstance(values, list) for label in values)
            label_chars = sum(
                len(label) for label in islice(group_labels, MAX_EXTRACT_LABELS) if isinstance(label, str)
            )
            context_chars = len(instruction) if isinstance(instruction, str) else 0
            examples = opts.get("examples")
            if isinstance(examples, list):
                for example in islice(cast("list[Any]", examples), _MAX_EXAMPLES):
                    text = cast("dict[str, Any]", example).get("text") if isinstance(example, dict) else None
                    context_chars += len(text) if isinstance(text, str) else 0
            return [len(groups) * (len(item.text or "") + context_chars) + label_chars for item in items]
        except Exception:  # noqa: BLE001 -- a cost estimate must never fail the request
            return None

    def _score_rows(
        self,
        texts: list[str],
        labels: list[str] | list[list[str]],
        *,
        classification_type: ClassificationType,
        prompt: str | None,
        examples: list[dict[str, Any]] | list[list[dict[str, Any]]] | None,
        batch_size: int = _PIPELINE_BATCH_SIZE,
        graphs: GraphMode = "off",
        flash: bool = True,
    ) -> list[list[float]]:
        """Each row's label scores, computed as the gliclass pipeline computes them.

        ``labels`` is one label list shared by every row, or one list per row
        (then ``examples`` is also one list per row, or None). Rows run in
        forward passes of at most ``batch_size``, by default the pipeline's
        sub-batches. A single-label row gets a softmax over the label slots a
        call with only its labels would have; a multi-label row a sigmoid per
        label. A single-label row with one label gets that label's sigmoid,
        since a softmax over one label would be 1.0 for any text. Each
        forward's scores come back in one device-to-host copy.
        ``graphs`` chooses how forwards run on CUDA (see ``cuda_graphs``).
        """
        pipe = self._require_pipe()
        shared = isinstance(labels[0], str)
        scores: list[list[float]] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                end = start + len(batch_texts)
                batch_labels = labels if shared else labels[start:end]
                batch_examples = examples if shared or examples is None else examples[start:end]
                inputs = pipe.prepare_inputs(
                    batch_texts, batch_labels, same_labels=shared, examples=batch_examples, prompt=prompt
                )
                logits = self._forward(pipe, inputs, batch_labels, same_labels=shared, graphs=graphs, flash=flash)
                row_labels = cast("list[list[str]]", [batch_labels] * len(batch_texts) if shared else batch_labels)
                probs = torch.sigmoid(logits) if classification_type == "multi-label" else None
                rows: list[torch.Tensor] = []
                for row, row_label_list in enumerate(row_labels):
                    count = len(row_label_list)
                    width = self._row_width(pipe, row_label_list, logits.shape[-1])
                    if width < count:
                        raise InputTooLongError(_ERR_INPUT_TOO_LONG)
                    if probs is not None:
                        rows.append(probs[row, :count])
                    elif count == 1:
                        # A softmax over one label is 1.0 whatever the text, so a
                        # lone label is scored on its own, as multi-label scores it.
                        rows.append(torch.sigmoid(logits[row, :1]))
                    elif width == logits.shape[-1]:
                        rows.append(torch.softmax(logits[row], dim=-1)[:count])
                    else:
                        rows.append(torch.softmax(logits[row, :width], dim=-1)[:count])
                values = torch.cat(rows).tolist()
                position = 0
                for row_label_list in row_labels:
                    scores.append(values[position : position + len(row_label_list)])
                    position += len(row_label_list)
        return scores

    def _forward(
        self,
        pipe: Any,
        inputs: Any,
        labels: list[str] | list[list[str]],
        *,
        same_labels: bool,
        graphs: GraphMode = "off",
        flash: bool = True,
    ) -> torch.Tensor:
        """Run the model on tokenized rows, passing the class-slot count the pipeline passes.

        With ``graphs`` other than "off", a CUDA graph replays the encoder
        when the model and shape allow it, and the scoring head runs on its
        output with this forward's class slots; otherwise it runs eagerly.
        A model loaded with ``modernbert_flash`` runs its encoder on packed
        rows instead, and the scoring head the same way.
        """
        forward_kwargs: dict[str, Any] = {}
        resolve_max_num_classes = getattr(pipe, "_resolve_max_num_classes", None)
        if resolve_max_num_classes is not None:
            forward_kwargs["max_num_classes"] = resolve_max_num_classes(labels, same_labels)
        classes = forward_kwargs.get("max_num_classes")
        try:
            runner = self._flash if flash else None
            if runner is not None:
                try:
                    logits = runner.run(inputs, classes)
                except Exception as exc:
                    if is_oom_error(exc):
                        raise
                    logits = self._answer_flash_failure(pipe, inputs, forward_kwargs, exc)
                if logits is not None:
                    return logits
            if self._graphs is not None:
                logits = self._graphs.run(dict(inputs), classes, graphs)
                if logits is not None:
                    return logits
            return pipe.model(**inputs, **forward_kwargs).logits
        except Exception as exc:
            # Graph memory is held until its graphs go; drop them so the
            # worker's OOM recovery can reuse it.
            if self._graphs is not None and is_oom_error(exc):
                self.release_optional_memory()
            raise

    def has_releasable_memory(self) -> bool:
        """True only when the graph runner is holding graphs or their buffers.

        A missing runner, or one that has not recorded anything, has nothing
        to drop. The counters are read without the runner lock: the monitor
        calls this on the event loop and must not block behind a forward.
        """
        runner = self._graphs
        if runner is None:
            return False
        try:
            return runner.graph_count > 0 or runner.held_bytes > 0
        except RuntimeError:
            # The inference thread may be mutating the runner's tables.
            # Skipping this tick is safer than taking the dispatch lock.
            return False

    def release_optional_memory(self) -> int:
        """Drop recorded CUDA graphs and return their accounted bytes.

        Uses the runner's ``clear()`` path, then ``torch.cuda.empty_cache()``
        when CUDA is available, so the graph pool can return to the device.
        ``empty_cache`` runs only after graphs or accounted bytes were
        actually dropped. Nothing held means no ``clear`` and no CUDA call.
        The count is ``CudaGraphRunner.held_bytes`` from before the clear:
        the runner's own tally of pool growth and recorded graphs, not a
        driver query. Without a GPU the bytes actually freed are not
        measurable; after a successful clear the runner accounts 0. Returns
        0 when no runner exists, which does not touch CUDA.
        """
        runner = self._graphs
        if runner is None or not self.has_releasable_memory():
            return 0
        released = runner.held_bytes
        runner.clear()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                logger.exception("GLiClass CUDA graph release could not empty the CUDA cache")
        return released_bytes(released)

    def _graph_runner(self, pipe: Any, tokenizer: PreTrainedTokenizerBase) -> CudaGraphRunner | None:
        """The CUDA graph runner for a loaded model; None when graphs are off or unsupported."""
        model = getattr(pipe, "model", None)
        if self._cuda_graphs == "off" or model is None:
            return None
        reason = unsupported_reason(model, getattr(pipe, "device", "cpu"))
        if reason is not None:
            logger.warning(
                "GLiClass cuda_graphs=%s does not apply to %s, which runs eagerly: %s",
                self._cuda_graphs,
                self._model_name_or_path,
                reason,
            )
            return None
        return CudaGraphRunner(
            model,
            pad_token_id=int(tokenizer.pad_token_id),
            pad_token_type_id=int(getattr(tokenizer, "pad_token_type_id", 0) or 0),
            max_length=int(pipe.max_length),
            mode=self._cuda_graphs,
            name=self._model_name_or_path,
        )

    def _answer_flash_failure(
        self, pipe: Any, inputs: Any, forward_kwargs: dict[str, Any], error: Exception
    ) -> torch.Tensor:
        """Answer a forward the flash encoder failed with the gliclass forward.

        When the gliclass forward succeeds, the failure was the flash path's:
        it is logged and the model runs the gliclass forward from then on. When
        the gliclass forward fails too, the input is at fault; its error
        propagates as it always has, and the flash encoder stays on.
        """
        logits = pipe.model(**inputs, **forward_kwargs).logits
        self._flash = None
        logger.error(
            "GLiClass flash encoder failed for %s on a forward the gliclass forward answers; "
            "the model runs the gliclass forward from now on",
            self._model_name_or_path,
            exc_info=error,
        )
        return logits

    def _flash_encoder(self, pipe: Any) -> ModernBertFlashEncoder | None:
        """The packed flash-attention encoder for a loaded model; None when it is off or does not apply."""
        model = getattr(pipe, "model", None)
        if not self._modernbert_flash or model is None:
            return None
        device = getattr(pipe, "device", "cpu")
        reason = flash_unsupported_reason(model, device)
        if reason is not None:
            # Off CUDA this is the expected fallback; on CUDA it is worth a look.
            log = logger.info if not str(device).startswith("cuda") else logger.warning
            log(
                "GLiClass modernbert_flash does not apply to %s, which runs the gliclass forward: %s",
                self._model_name_or_path,
                reason,
            )
            return None
        return ModernBertFlashEncoder(model, max_length=int(pipe.max_length))

    @staticmethod
    def _row_width(pipe: Any, labels: list[str], batch_width: int) -> int:
        """Class slots a forward over only this row's labels would score.

        With the default dynamic allocation that is one slot per label, fewer
        than a batch of rows with more labels gets. Fixed allocations give
        every row the batch's width.
        """
        resolve_max_num_classes = getattr(pipe, "_resolve_max_num_classes", None)
        width = resolve_max_num_classes(labels, True) if resolve_max_num_classes is not None else None
        return batch_width if width is None else min(int(width), batch_width)

    def _joint_scores(
        self,
        texts: list[str],
        label_groups: list[tuple[str, list[str]]],
        flat_labels: list[str],
        classification_type: ClassificationType,
        prompt: str | None,
        examples: list[dict[str, Any]] | None,
        *,
        graphs: GraphMode = "off",
        flash: bool = True,
    ) -> list[list[float]]:
        """Score all groups' labels in one row per text and normalize per group.

        All groups share one forward pass per text, as the gliclass pipeline
        encodes a dict of labels ("group.label" after flattening). The
        pipeline's own single-label mode applies one softmax across every
        flattened label, which makes a group's scores depend on the other
        groups. Here each group gets its own softmax over the raw logits
        instead; multi-label scores are independent sigmoids either way.
        """
        pipe = self._require_pipe()
        num_labels = len(flat_labels)

        chunks: list[torch.Tensor] = []
        with torch.inference_mode(), _overflow_errors_as_input_too_long():
            for start in range(0, len(texts), _PIPELINE_BATCH_SIZE):
                inputs = pipe.prepare_inputs(
                    texts[start : start + _PIPELINE_BATCH_SIZE],
                    flat_labels,
                    same_labels=True,
                    examples=examples,
                    prompt=prompt,
                )
                logits = self._forward(pipe, inputs, flat_labels, same_labels=True, graphs=graphs, flash=flash)
                if logits.shape[-1] < num_labels:
                    raise InputTooLongError(_ERR_INPUT_TOO_LONG)
                chunks.append(logits[:, :num_labels].float())

            logits = torch.cat(chunks)
            if classification_type == "multi-label":
                scores = torch.sigmoid(logits)
            else:
                scores = torch.empty_like(logits)
                start = 0
                for _, group_labels in label_groups:
                    end = start + len(group_labels)
                    scores[:, start:end] = torch.softmax(logits[:, start:end], dim=-1)
                    start = end
        return scores.cpu().tolist()

    def _extract_separate(
        self,
        texts: list[str | None],
        label_groups: list[tuple[str, list[str]]],
        *,
        classification_type: ClassificationType,
        prompt: str | None,
        examples: list[dict[str, Any]] | None,
        threshold: float,
        overflow_policy: OverflowPolicy,
        tokens: _RequestTokens,
        graphs: GraphMode = "off",
        flash: bool = True,
    ) -> ExtractOutput:
        """Encode the document once per group, with only that group's labels.

        Each row is what a request with ``labels`` set to the group's labels
        encodes: its overflow policy, window check and metering apply per
        row. An item whose labels do not fit in one of its rows, or whose
        row leaves no room for its document, fails with ``INPUT_TOO_LONG``,
        is billed nothing and is not checked against the remaining groups;
        the other items still run. A group whose labels cannot fit the
        window refuses the request whatever the documents. ``texts`` holds
        each document's readable prefix, or None for one whose readable part
        exceeds the per-group character bound.

        The first group's context is tokenized and checked alone, so a
        request whose instruction and examples cannot fit is refused before
        the other groups' contexts are built.
        """
        group_examples = self._examples_by_group(examples, label_groups)
        item_count = len(texts)
        sparse = _ERR_ITEM_DOCUMENT_TOO_SPARSE.format(limit=_row_char_limit(len(label_groups), self._window()))
        failures: list[str | None] = [None if text is not None else sparse for text in texts]
        counts: list[int] | None = [0] * item_count
        item_rows: list[list[str]] = [[] for _ in range(item_count)]
        item_lengths: list[list[int]] | None = [[] for _ in range(item_count)]
        for group, (_, group_labels) in enumerate(label_groups):
            # Once every item has failed, the remaining groups still run their
            # request checks (overflow policy, label window) on no rows.
            alive = [index for index, failure in enumerate(failures) if failure is None]
            if group == 1:
                self._contexts(
                    tokens,
                    [
                        (labels, prompt, group_examples[later] if group_examples is not None else None)
                        for later, (_, labels) in enumerate(label_groups[1:], start=1)
                    ],
                    overflow=overflow_policy != "default",
                )
            row_examples = group_examples[group] if group_examples is not None else None
            row_texts, row_overflows = self._apply_overflow_policy(
                [cast("str", texts[index]) for index in alive],
                group_labels,
                overflow_policy,
                prompt=prompt,
                examples=row_examples,
                tokens=tokens,
            )
            layout = self._request_layout(group_labels, prompt, row_examples, tokens)
            row_failures = self._item_failures(
                row_texts, layout, group_labels, prompt, row_examples, tokens=tokens, overflow_policy=overflow_policy
            )
            row_failures = [overflow or failure for overflow, failure in zip(row_overflows, row_failures, strict=True)]
            row_counts = self._input_token_counts(
                row_texts, prompt, row_examples, layout, [True] * len(alive), tokens=tokens
            )
            row_lengths = None if layout is None else self._row_lengths(row_texts, layout, tokens)
            if row_counts is None:
                counts = None
            if row_lengths is None:
                item_lengths = None
            for position, index in enumerate(alive):
                if row_failures[position] is not None:
                    failures[index] = row_failures[position]
                    continue
                item_rows[index].append(row_texts[position])
                if counts is not None and row_counts is not None:
                    counts[index] += row_counts[position]
                if item_lengths is not None and row_lengths is not None:
                    item_lengths[index].append(row_lengths[position])
        if counts is not None:
            counts = [count if failure is None else 0 for count, failure in zip(counts, failures, strict=True)]
        errors = (
            None
            if all(failure is None for failure in failures)
            else [
                None if failure is None else ExtractItemError(code=ErrorCode.INPUT_TOO_LONG.value, message=failure)
                for failure in failures
            ]
        )
        kept = [index for index, failure in enumerate(failures) if failure is None]
        rows = self._separate_scores(
            [item_rows[index] for index in kept],
            label_groups,
            classification_type=classification_type,
            prompt=prompt,
            group_examples=group_examples,
            row_lengths=None if item_lengths is None else [item_lengths[index] for index in kept],
            graphs=graphs,
            flash=flash,
        )
        return self._grouped_output(
            rows,
            label_groups,
            classification_type=classification_type,
            threshold=threshold,
            kept=kept,
            item_count=item_count,
            errors=errors,
            input_token_counts=counts,
        )

    def _separate_scores(
        self,
        item_rows: list[list[str]],
        label_groups: list[tuple[str, list[str]]],
        *,
        classification_type: ClassificationType,
        prompt: str | None,
        group_examples: list[list[dict[str, Any]]] | None,
        row_lengths: list[list[int]] | None = None,
        graphs: GraphMode = "off",
        flash: bool = True,
    ) -> list[list[float]]:
        """Scores of every (item, group) row, flattened per item in group order.

        ``item_rows[i][g]`` is item ``i``'s document as group ``g`` encodes it,
        and ``row_lengths[i][g]`` that row's estimated token length.
        Uni-encoder rows of different groups share forward passes, packed by
        ``_row_chunks``. Other architectures take one label set per forward,
        so their rows run group by group.
        """
        if not item_rows:
            return []
        group_count = len(label_groups)
        pipe = self._require_pipe()
        config = getattr(getattr(pipe, "model", None), "config", None)
        per_row: list[list[float]] = []
        with _overflow_errors_as_input_too_long():
            if getattr(config, "architecture_type", None) == "uni-encoder":
                row_texts = [text for texts in item_rows for text in texts]
                row_labels = [group_labels for _ in item_rows for _, group_labels in label_groups]
                row_examples = (
                    [group_examples[group] for _ in item_rows for group in range(group_count)]
                    if group_examples is not None
                    else None
                )
                lengths = None if row_lengths is None else [length for item in row_lengths for length in item]
                per_row = [[] for _ in row_texts]
                for chunk in self._row_chunks(lengths, len(row_texts), pipe.max_length):
                    scored = self._score_rows(
                        [row_texts[row] for row in chunk],
                        [row_labels[row] for row in chunk],
                        classification_type=classification_type,
                        prompt=prompt,
                        examples=None if row_examples is None else [row_examples[row] for row in chunk],
                        batch_size=len(chunk),
                        graphs=graphs,
                        flash=flash,
                    )
                    for row, row_scores in zip(chunk, scored, strict=True):
                        per_row[row] = row_scores
            else:
                by_group = [
                    self._score_rows(
                        [texts[group] for texts in item_rows],
                        group_labels,
                        classification_type=classification_type,
                        prompt=prompt,
                        examples=group_examples[group] if group_examples is not None else None,
                        graphs=graphs,
                        flash=flash,
                    )
                    for group, (_, group_labels) in enumerate(label_groups)
                ]
                per_row = [by_group[group][item] for item in range(len(item_rows)) for group in range(group_count)]
        return [
            [score for row in per_row[item * group_count : (item + 1) * group_count] for score in row]
            for item in range(len(item_rows))
        ]

    def _row_lengths(self, texts: list[str], layout: _RequestLayout, tokens: _RequestTokens) -> list[int]:
        """Estimated token length of each row: its document, label prompt, context and special tokens.

        The parts are tokenized apart, so a row can differ from its estimate
        by a token or two where they meet.
        """
        pipe = self._require_pipe()
        overhead = layout.overhead_tokens + self._special_count
        return [min(pipe.max_length, len(ids) + overhead) for ids in tokens.cut(texts, layout.window)]

    @staticmethod
    def _row_chunks(lengths: list[int] | None, count: int, max_length: int) -> list[list[int]]:
        """Group row indices into forward passes of at most ``_PIPELINE_BATCH_SIZE * max_length`` padded tokens.

        That is the most a labels request's sub-batch of eight full-window
        rows pads to. Rows are packed longest first, so rows of similar
        length share padding and many short rows share one forward pass.
        Without length estimates, rows run in order, eight per forward.
        """
        if lengths is None:
            return [
                list(range(start, min(start + _PIPELINE_BATCH_SIZE, count)))
                for start in range(0, count, _PIPELINE_BATCH_SIZE)
            ]
        budget = _PIPELINE_BATCH_SIZE * max_length
        order = sorted(range(count), key=lambda row: lengths[row], reverse=True)
        chunks: list[list[int]] = []
        start = 0
        while start < count:
            size = max(1, min(count - start, budget // max(1, lengths[order[start]])))
            chunks.append(order[start : start + size])
            start += size
        return chunks

    def _grouped_output(
        self,
        rows: list[list[float]],
        label_groups: list[tuple[str, list[str]]],
        *,
        classification_type: ClassificationType,
        threshold: float,
        kept: list[int],
        item_count: int,
        errors: list[ExtractItemError | None] | None,
        input_token_counts: list[int] | None,
    ) -> ExtractOutput:
        """One answer per group from each kept item's scores, in flattened group order.

        A single-label group answers like a choice question:
        ``{"type": "choice", "choice", "probabilities", "confidence"}`` with
        ``confidence = 1 - H(p) / log(k)``. A multi-label group answers
        ``{"labels", "probabilities"}``.
        """
        # Multi-label groups list the labels at or above the request threshold,
        # or at or above 0.5 (an even sigmoid) when no threshold is set.
        selection_threshold = threshold if threshold > 0.0 else _DEFAULT_MULTI_LABEL_THRESHOLD

        all_classifications: list[list[Classification]] = [[] for _ in range(item_count)]
        all_data: list[dict[str, Any]] = [{} for _ in range(item_count)]
        for index, row in zip(kept, rows, strict=True):
            position = 0
            answers: dict[str, dict[str, Any]] = {}
            classifications: list[Classification] = []
            for group, group_labels in label_groups:
                probabilities: dict[str, float] = {}
                for label in group_labels:
                    score = self._validate_score(row[position])
                    position += 1
                    probabilities[label] = score
                    classifications.append(Classification(label=f"{group}{_LABEL_GROUP_SEPARATOR}{label}", score=score))
                if classification_type == "single-label":
                    answers[group] = {
                        "type": "choice",
                        "choice": max(probabilities, key=probabilities.__getitem__),
                        "probabilities": probabilities,
                        "confidence": _choice_confidence(list(probabilities.values())),
                    }
                else:
                    answers[group] = {
                        "labels": [label for label, score in probabilities.items() if score >= selection_threshold],
                        "probabilities": probabilities,
                    }
            if threshold > 0.0:
                classifications = [c for c in classifications if c["score"] >= threshold]
            classifications.sort(key=lambda x: x["score"], reverse=True)
            all_classifications[index] = classifications
            all_data[index] = answers

        return ExtractOutput(
            entities=[[] for _ in range(item_count)],
            classifications=all_classifications,
            data=all_data,
            errors=errors,
            input_token_counts=input_token_counts,
        )

    @staticmethod
    def _examples_by_group(
        examples: list[dict[str, Any]] | None,
        label_groups: list[tuple[str, list[str]]],
    ) -> list[list[dict[str, Any]]] | None:
        """Each group's view of the examples: every example, with only that group's labels.

        Example labels arrive flattened (``"group.label"``); the flattened
        names are unique, so each maps back to one group.
        """
        if examples is None:
            return None
        owner = {
            f"{group}{_LABEL_GROUP_SEPARATOR}{label}": (index, label)
            for index, (group, group_labels) in enumerate(label_groups)
            for label in group_labels
        }
        by_group: list[list[dict[str, Any]]] = [[] for _ in label_groups]
        for example in examples:
            chosen: list[list[str]] = [[] for _ in label_groups]
            for flat in example["labels"]:
                group, label = owner[flat]
                chosen[group].append(label)
            for group, group_labels in enumerate(chosen):
                by_group[group].append({"text": example["text"], "labels": group_labels})
        return by_group

    @staticmethod
    def _validate_classification_type(value: object) -> ClassificationType:
        if value == "single-label":
            return "single-label"
        if value == "multi-label":
            return "multi-label"
        raise InvalidInputError("GLiClass classification_type must be 'single-label' or 'multi-label'")

    @staticmethod
    def _requested_group_encoding(options: dict[str, Any]) -> GroupEncoding:
        """The request's group encoding: the default when the option is absent.

        The batching cost and ``extract`` both read it here, so a value one
        of them rejects can never be costed as another encoding.
        """
        if "group_encoding" not in options:
            return _DEFAULT_GROUP_ENCODING
        value = options["group_encoding"]
        if isinstance(value, str) and value in ("separate", "joint"):
            return cast("GroupEncoding", value)
        raise InvalidInputError("GLiClass group_encoding must be 'separate' or 'joint'")

    @classmethod
    def _validate_group_encoding(
        cls, options: dict[str, Any], label_groups: list[tuple[str, list[str]]] | None
    ) -> GroupEncoding:
        encoding = cls._requested_group_encoding(options)
        if "group_encoding" in options and label_groups is None:
            raise InvalidInputError("GLiClass group_encoding applies only with options.label_groups")
        return encoding

    def _request_cuda_graphs(self, opts: dict[str, Any]) -> GraphMode:
        """The graph mode for a request: the load-time mode, unless the request opts out."""
        if "cuda_graphs" not in opts:
            return self._cuda_graphs
        value = opts["cuda_graphs"]
        # ``False`` is how YAML reads an unquoted ``off`` in a profile's runtime options.
        if value is False or (isinstance(value, str) and value == "off"):
            return "off"
        raise InvalidInputError(
            "GLiClass options.cuda_graphs accepts only 'off', to run a request eagerly. "
            "CUDA graphs are enabled when the model loads, with adapter_options.loadtime.cuda_graphs."
        )

    def _check_group_count(self, label_groups: list[tuple[str, list[str]]]) -> None:
        """Bound the rows a separate-group request adds per item: one full row per group."""
        window = self._max_seq_length or getattr(self._pipe, "max_length", None)
        limit = _MAX_LABEL_GROUPS
        if isinstance(window, int) and window > 0:
            limit = max(1, min(limit, _MAX_ITEM_ROW_TOKENS // window))
        if len(label_groups) > limit:
            raise InvalidInputError(
                f"GLiClass encodes the document once per label group and accepts at most {limit} groups "
                f"per request (got {len(label_groups)}); send fewer groups, or options.group_encoding='joint'"
            )

    @staticmethod
    def _validate_instruction(instruction: object) -> str | None:
        if instruction is None:
            return None
        if not isinstance(instruction, str):
            raise InvalidInputError("GLiClass instruction must be a string")
        if len(instruction) > _MAX_INSTRUCTION_CHARS:
            raise InvalidInputError(f"GLiClass instruction must be at most {_MAX_INSTRUCTION_CHARS} characters")
        return instruction if instruction.strip() else None

    @classmethod
    def _validate_label_groups(cls, value: Any) -> list[tuple[str, list[str]]] | None:
        if value is None:
            return None
        if not isinstance(value, dict) or not value:
            raise InvalidInputError(
                "GLiClass label_groups must be a non-empty object mapping group names to label lists"
            )
        groups: list[tuple[str, list[str]]] = []
        for name, group_labels in value.items():
            if not isinstance(name, str) or not name.strip():
                raise InvalidInputError("GLiClass label_groups names must be non-empty strings")
            if not isinstance(group_labels, list) or not group_labels:
                raise InvalidInputError(f"GLiClass label_groups[{name!r}] must be a non-empty list of labels")
            groups.append((name.strip(), cls._validate_labels(group_labels)))
        if len({name for name, _ in groups}) != len(groups):
            raise InvalidInputError("GLiClass label_groups names must be unique")
        return groups

    @staticmethod
    def _flatten_label_groups(
        label_groups: list[tuple[str, list[str]]],
        classification_type: ClassificationType,
    ) -> list[str]:
        flat: list[str] = []
        for name, group_labels in label_groups:
            if classification_type == "single-label" and len(group_labels) < 2:
                raise InvalidInputError(f"GLiClass single-label group {name!r} needs at least two labels")
            flat.extend(f"{name}{_LABEL_GROUP_SEPARATOR}{label}" for label in group_labels)
        if len(flat) > MAX_EXTRACT_LABELS:
            raise InvalidInputError(f"GLiClass label_groups must contain at most {MAX_EXTRACT_LABELS} labels in total")
        if len(set(flat)) != len(flat):
            raise InvalidInputError(
                f"GLiClass label_groups repeat a label once group and label names are joined with "
                f"{_LABEL_GROUP_SEPARATOR!r}"
            )
        return flat

    @staticmethod
    def _validate_examples(
        value: Any,
        labels: list[str],
        label_groups: list[tuple[str, list[str]]] | None,
    ) -> list[dict[str, Any]] | None:
        """Normalize few-shot examples to the pipeline's ``{"text", "labels"}`` form.

        Example labels must come from the request's own label set. With
        ``label_groups`` they may be written as ``"group.label"`` strings or
        as an object mapping a group to one label or a list of labels.
        """
        if value is None:
            return None
        if not isinstance(value, list):
            raise InvalidInputError("GLiClass examples must be a list of {text, labels} objects")
        if not value:
            return None
        if len(value) > _MAX_EXAMPLES:
            raise InvalidInputError(f"GLiClass examples must contain at most {_MAX_EXAMPLES} entries")
        allowed = set(labels)
        groups = dict(label_groups) if label_groups is not None else None
        normalized: list[dict[str, Any]] = []
        for index, entry in enumerate(value):
            where = f"GLiClass examples[{index}]"
            if not isinstance(entry, dict) or set(entry) != _EXAMPLE_KEYS:
                raise InvalidInputError(f"{where} must be an object with exactly 'text' and 'labels'")
            example = cast("dict[str, Any]", entry)
            text = example["text"]
            if not isinstance(text, str) or not text.strip():
                raise InvalidInputError(f"{where}.text must be a non-empty string")
            if len(text) > _MAX_EXAMPLE_TEXT_CHARS:
                raise InvalidInputError(f"{where}.text must be at most {_MAX_EXAMPLE_TEXT_CHARS} characters")
            raw_labels = example["labels"]
            example_labels: list[str] = []
            # An example can name each requested label at most once; a longer
            # list is refused before it is walked.
            if isinstance(raw_labels, (dict, list)) and len(raw_labels) > len(labels):
                raise InvalidInputError(f"{where}.labels names more labels than the request has")
            if isinstance(raw_labels, dict):
                if groups is None:
                    raise InvalidInputError(f"{where}.labels can be an object only when label_groups is set")
                for group, chosen in cast("dict[Any, Any]", raw_labels).items():
                    if not isinstance(group, str) or group.strip() not in groups:
                        raise InvalidInputError(f"{where}.labels names an unknown group {group!r}")
                    chosen_labels = _string_list([chosen] if isinstance(chosen, str) else chosen)
                    if chosen_labels is None:
                        raise InvalidInputError(f"{where}.labels[{group!r}] must be a label or a list of labels")
                    if len(chosen_labels) > len(groups[group.strip()]):
                        raise InvalidInputError(f"{where}.labels[{group!r}] names more labels than the group has")
                    for label in chosen_labels:
                        if label.strip() not in groups[group.strip()]:
                            raise InvalidInputError(f"{where} uses {label!r}, which is not a label of group {group!r}")
                        example_labels.append(f"{group.strip()}{_LABEL_GROUP_SEPARATOR}{label.strip()}")
            elif isinstance(raw_labels, list):
                flat_labels = _string_list(raw_labels)
                if flat_labels is None:
                    raise InvalidInputError(f"{where}.labels must be a list of strings")
                example_labels = [label.strip() for label in flat_labels]
                unknown = [label for label in example_labels if label not in allowed]
                if unknown:
                    raise InvalidInputError(f"{where} uses labels outside the requested label set: {unknown}")
            else:
                raise InvalidInputError(f"{where}.labels must be a list of labels")
            normalized.append({"text": text, "labels": list(dict.fromkeys(example_labels))})
        return normalized

    @staticmethod
    def _validate_labels(labels: list[str] | None) -> list[str]:
        if not labels:
            raise InvalidInputError(_ERR_REQUIRES_LABELS)
        if any(not isinstance(label, str) or not label.strip() for label in labels):
            raise InvalidInputError("GLiClass labels must be non-empty strings")
        normalized = [label.strip() for label in labels]
        if len(set(normalized)) != len(normalized):
            raise InvalidInputError("GLiClass labels must be unique")
        return normalized

    @staticmethod
    def _validate_threshold(value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise InvalidInputError("GLiClass threshold must be a finite number between 0 and 1")
        try:
            threshold = float(value)
        except OverflowError as exc:
            raise InvalidInputError("GLiClass threshold must be a finite number between 0 and 1") from exc
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise InvalidInputError("GLiClass threshold must be a finite number between 0 and 1")
        return threshold

    @staticmethod
    def _validate_score(value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("GLiClass returned an invalid classification score")
        try:
            score = float(value)
        except OverflowError as exc:
            raise ValueError("GLiClass returned an invalid classification score") from exc
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("GLiClass returned an invalid classification score")
        return score

    def _contexts(
        self,
        tokens: _RequestTokens,
        contexts: list[tuple[list[str], str | None, list[dict[str, Any]] | None]],
        *,
        overflow: bool,
    ) -> list[_Context]:
        """Tokenize the (labels, instruction, examples) contexts a request encodes, in one call.

        ``overflow`` also tokenizes each context's pipeline input with an
        empty document, which the overflow policies measure. Contexts the
        request already tokenized are reused.
        """
        entries: list[_Context] = []
        pending: list[tuple[_Context, list[str] | None, str | None]] = []
        for labels, prompt, examples in contexts:
            key = (
                tuple(labels),
                prompt,
                None if examples is None else tuple((e["text"], tuple(e["labels"])) for e in examples),
            )
            context = tokens.contexts.setdefault(key, _Context())
            entries.append(context)
            parts = self._layout_strings(labels, prompt, examples) if context.parts is None else None
            empty = None
            if overflow and context.overflow_tokens is None:
                pipe = self._require_pipe()
                empty = pipe.prepare_input(text="", labels=labels, **_pipeline_context(prompt, examples))
            pending.append((context, parts, empty))
        # Each distinct string is tokenized once per call: the instruction and
        # example texts repeat in every group's context.
        strings = list(
            dict.fromkeys(
                string
                for _, parts, empty in pending
                for string in [*(parts or []), *([empty] if empty is not None else [])]
                if string not in tokens.context_ids
            )
        )
        if strings:
            if self._tokenizer is None:
                raise RuntimeError(ERR_NOT_LOADED)
            encoded = self._tokenizer(strings, add_special_tokens=False)["input_ids"]
            tokens.context_ids.update(zip(strings, encoded, strict=True))
        for context, parts, empty in pending:
            if parts is not None:
                context.parts = [tokens.context_ids[part] for part in parts]
            if empty is not None:
                context.overflow_tokens = len(tokens.context_ids[empty])
        return entries

    def _layout_strings(
        self,
        labels: list[str],
        prompt: str | None,
        examples: list[dict[str, Any]] | None,
    ) -> list[str]:
        """The parts of a context the label-fit check measures; none unless the model is a uni-encoder.

        Only uni-encoder GLiClass models put label markers in their input.
        """
        pipe = self._pipe
        config = getattr(getattr(pipe, "model", None), "config", None)
        if (
            pipe is None
            or config is None
            or self._tokenizer is None
            or getattr(config, "architecture_type", None) != "uni-encoder"
        ):
            return []
        label_prompt = "".join(f"{pipe.label_token}{label}" for label in labels) + pipe.sep_token
        parts = [label_prompt, *([prompt] if prompt else []), *(example["text"] for example in examples or [])]
        if examples:
            parts.append(pipe._format_examples_for_input(examples))
        return parts

    def _request_layout(
        self,
        labels: list[str],
        prompt: str | None,
        examples: list[dict[str, Any]] | None,
        tokens: _RequestTokens | None = None,
    ) -> _RequestLayout | None:
        """The token layout every item of a request shares (see ``_compute_layout``)."""
        tokens = tokens or _RequestTokens(self._tokenizer)
        (context,) = self._contexts(tokens, [(labels, prompt, examples)], overflow=False)
        if not context.has_layout:
            context.layout = self._compute_layout(context.parts or [], labels, prompt, examples)
            context.has_layout = True
        return context.layout

    def _overflow_label_tokens(
        self,
        labels: list[str],
        prompt: str | None,
        examples: list[dict[str, Any]] | None,
        tokens: _RequestTokens,
    ) -> int:
        """Tokens of the pipeline input with an empty document: labels, instruction and examples."""
        (context,) = self._contexts(tokens, [(labels, prompt, examples)], overflow=True)
        if context.overflow_tokens is None:
            raise RuntimeError(ERR_NOT_LOADED)
        return context.overflow_tokens

    def _compute_layout(
        self,
        parts: list[list[int]],
        labels: list[str],
        prompt: str | None,
        examples: list[dict[str, Any]] | None,
    ) -> _RequestLayout | None:
        """The layout of a context from its tokenized parts (see ``_layout_strings``).

        Returns None when the model does not put label markers in its input
        (only uni-encoder GLiClass models do), so there is nothing to check.

        Raises:
            InputTooLongError: If the label prompt alone overflows the window.
            InvalidInputError: If the instruction and examples leave no room
                for the document.
        """
        pipe = self._pipe
        config = getattr(getattr(pipe, "model", None), "config", None)
        if not parts or pipe is None or config is None:
            return None
        label_ids = parts[0]
        markers = [position for position, token in enumerate(label_ids) if token == config.class_token_index]
        if len(markers) < len(labels):
            return None
        window = pipe.max_length - self._special_count
        if markers[-1] >= window:
            raise InputTooLongError(_ERR_INPUT_TOO_LONG)
        prompt_tokens = len(parts[1]) if prompt else 0
        first_example = 2 if prompt else 1
        example_count = len(examples or [])
        example_text_tokens = sum(len(ids) for ids in parts[first_example : first_example + example_count])
        examples_tokens = len(parts[-1]) if examples else 0
        if (prompt or examples) and len(label_ids) + prompt_tokens + examples_tokens >= window:
            raise InvalidInputError(
                "GLiClass instruction, examples and labels leave no room for the document in the "
                f"model's {window}-token window; shorten the instruction or send fewer examples"
            )
        prompt_first = bool(getattr(config, "prompt_first", False))
        return _RequestLayout(
            prompt_first=prompt_first,
            window=window,
            label_tokens=len(label_ids),
            last_marker=markers[-1],
            context_tokens=prompt_tokens + example_text_tokens,
            overhead_tokens=len(label_ids) + prompt_tokens + examples_tokens,
            document_room=window - len(label_ids) - prompt_tokens if prompt_first else window,
        )

    def _item_failures(
        self,
        texts: list[str],
        layout: _RequestLayout | None,
        labels: list[str],
        prompt: str | None,
        examples: list[dict[str, Any]] | None,
        *,
        tokens: _RequestTokens | None = None,
        overflow_policy: OverflowPolicy = DEFAULT_OVERFLOW_POLICY,
    ) -> list[str | None]:
        """Why each item cannot be scored as sent (an ``INPUT_TOO_LONG`` message), or None.

        A model that reads the labels first keeps every label and cuts the
        document to the room left after the label prompt and instruction.
        Under the default overflow policy, when that room is under
        ``_MIN_DOCUMENT_TOKENS`` the model might read none of the document,
        so every item is refused. Otherwise a longer document is cut, as
        ``truncate_text`` would cut it. ``truncate_text`` and ``error`` have
        already cut or checked each document against the room, and refused
        the request when the labels leave none (see
        ``_apply_overflow_policy``).

        A model that reads the document first keeps the document and loses
        the labels past the window, so an item is refused when its document
        pushes a label marker out. Documents are tokenized once, on their own.
        Tokenizing a document next to the label prompt can differ from that by
        a token or two (a trailing space before a marker, for example), so
        items within a few tokens of the window edge are checked exactly on
        their fused encoding. Counting up to that margin past the window means
        a document that fills the window by itself is refused without the
        exact check.
        """
        if layout is None or self._tokenizer is None:
            return [None] * len(texts)
        if layout.prompt_first:
            no_room = overflow_policy == "default" and layout.document_room < _MIN_DOCUMENT_TOKENS
            return [_ERR_ITEM_NO_ROOM_FOR_DOCUMENT if no_room else None] * len(texts)
        tokens = tokens or _RequestTokens(self._tokenizer)
        failures: list[str | None] = []
        for text, ids in zip(texts, tokens.cut(texts, layout.window + _FIT_MARGIN_TOKENS), strict=True):
            estimate = len(ids) + layout.last_marker
            if estimate < layout.window - _FIT_MARGIN_TOKENS:
                fits = True
            elif estimate >= layout.window + _FIT_MARGIN_TOKENS:
                fits = False
            else:
                fits = self._labels_survive(text, list(ids[: layout.window]), labels, prompt, examples)
            failures.append(None if fits else _ERR_ITEM_LABELS_TRUNCATED)
        return failures

    def _labels_survive(
        self,
        text: str,
        text_ids: list[int],
        labels: list[str],
        prompt: str | None,
        examples: list[dict[str, Any]] | None,
    ) -> bool:
        """Exact check: count the label markers left in the truncated fused input."""
        pipe = self._pipe
        tokenizer = self._tokenizer
        if pipe is None or tokenizer is None:
            return False
        marker = pipe.model.config.class_token_index
        fused = pipe.prepare_input(text, labels, examples, prompt)
        ids = tokenizer(fused, truncation=True, max_length=pipe.max_length)["input_ids"]
        # Markers written in the document itself come first and are not labels.
        return ids.count(marker) >= text_ids.count(marker) + len(labels)

    @staticmethod
    def _item_errors(failures: list[str | None]) -> list[ExtractItemError | None] | None:
        """Per-item INPUT_TOO_LONG for items that cannot be scored as sent (see ``_item_failures``).

        Reporting these per item keeps one oversized document from failing
        every request batched with it.
        """
        if all(failure is None for failure in failures):
            return None
        return [
            None if failure is None else ExtractItemError(code=ErrorCode.INPUT_TOO_LONG.value, message=failure)
            for failure in failures
        ]

    def _input_token_counts(
        self,
        texts: list[str],
        prompt: str | None,
        examples: list[dict[str, Any]] | None,
        layout: _RequestLayout | None,
        fits: list[bool],
        *,
        tokens: _RequestTokens | None = None,
    ) -> list[int] | None:
        """Billable input tokens per item, for one encoded row per item.

        Each row is billed for its document and for the free-form request
        text encoded with it: the instruction and the few-shot example texts.
        Label names (including the labels attached to examples) and the
        pipeline's marker tokens are not billed. With an instruction or
        examples, a row's total is capped at the model window minus the
        label prompt, the most free-form text it can encode, unless the
        document count alone is already higher. A document counts at most
        the tokens of it the model reads (``document_room``), so a model that
        reads the labels first counts what its window keeps after them, as
        ``truncate_text`` would. Items refused because their labels would be
        cut off, or because the labels leave no room for the document, are
        billed nothing.
        """
        counts = self._doc_input_token_counts(texts, tokens)
        if counts is None:
            return None
        if layout is not None:
            readable = max(layout.document_room, 0) + self._special_count
            counts = [min(count, readable) for count in counts]
        if prompt or examples:
            if layout is not None:
                context_tokens = layout.context_tokens
                cap = layout.window + self._special_count - layout.label_tokens
            else:
                context_tokens = self._context_token_count(prompt, examples)
                if context_tokens is None:
                    return None
                cap = self._max_seq_length
            counts = [count if cap is None else max(count, min(count + context_tokens, cap)) for count in counts]
            if cap is None:
                counts = [count + context_tokens for count in counts]
        return [count if ok else 0 for count, ok in zip(counts, fits, strict=True)]

    def _context_token_count(self, prompt: str | None, examples: list[dict[str, Any]] | None) -> int | None:
        if self._tokenizer is None:
            return None
        parts = ([prompt] if prompt else []) + [example["text"] for example in examples or []]
        try:
            return sum(len(ids) for ids in self._tokenizer(parts, add_special_tokens=False)["input_ids"])
        except Exception:  # noqa: BLE001 -- metering must not fail classification
            return None

    def _check_label_size(self, labels: list[str]) -> None:
        """Refuse label sets whose text cannot fit the model window, before tokenizing.

        A token covers at most ``_max_token_chars`` characters (the longest
        vocabulary entry), and label text averages far fewer: at most
        ``_MAX_LABEL_CHARS_PER_TOKEN``. A label prompt longer than that many
        characters per token of the window needs more tokens than the window
        holds, so it can never be scored correctly, and only tokenizing it
        would take time proportional to its size.
        """
        window = self._max_seq_length or getattr(self._pipe, "max_length", None)
        if not isinstance(window, int):
            return
        limit = min(self._max_token_chars, _MAX_LABEL_CHARS_PER_TOKEN) * window
        total = sum(len(label) for label in labels)
        if total > limit:
            raise InvalidInputError(
                f"GLiClass labels total {total} characters; at most {limit} can fit in the model's "
                f"{window}-token window"
            )

    @staticmethod
    def _check_context_size(prompt: str | None, examples: list[dict[str, Any]] | None) -> None:
        """Bound the free-form text fused into every item, before any tokenization."""
        size = len(prompt or "")
        for example in examples or []:
            size += len(example["text"]) + sum(len(label) for label in example["labels"])
        if size > _MAX_CONTEXT_CHARS:
            raise InvalidInputError(
                f"GLiClass instruction and examples must total at most {_MAX_CONTEXT_CHARS} characters"
            )

    def _doc_input_token_counts(self, texts: list[str], tokens: _RequestTokens | None = None) -> list[int] | None:
        """Count document-only model-tokenizer input units for billing.

        GLiClass fuses the request's label schema with every document. The
        label prompt is reusable request schema rather than billed content, so
        this mirrors the GLiNER family contract and counts each post-policy
        document with the model tokenizer, including its normal special tokens.
        The tokenizer truncates content to ``max_seq_length`` minus the
        special tokens and then adds them, so the count is the document's
        content tokens cut to that length, plus the special tokens.
        """
        if self._tokenizer is None:
            return None
        special = self._special_count
        try:
            if self._max_seq_length is None:
                content = tokens.full(texts) if tokens is not None else None
                if content is None:
                    encoded = self._tokenizer(texts, add_special_tokens=True)
                    return [len(input_ids) for input_ids in encoded["input_ids"]]
                return [len(ids) + special for ids in content]
            if tokens is None or self._max_seq_length <= special:
                encoded = self._tokenizer(
                    texts, add_special_tokens=True, truncation=True, max_length=self._max_seq_length
                )
                counts = [len(input_ids) for input_ids in encoded["input_ids"]]
                return counts if len(counts) == len(texts) else None
            return [len(ids) + special for ids in tokens.cut(texts, self._max_seq_length - special)]
        except Exception:  # noqa: BLE001 -- metering must not fail classification
            return None
