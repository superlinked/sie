from __future__ import annotations

import copy
import gc
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar, cast

from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._types import ERR_NOT_LOADED
from sie_server.adapters._utils import grouped_score_pairs
from sie_server.adapters.base import ModelAdapter, ModelCapabilities, ModelDims
from sie_server.core import gc_heap

if TYPE_CHECKING:
    import torch

    from sie_server.core.inference_output import ScoreOutput
    from sie_server.types.inputs import Item

logger = logging.getLogger(__name__)

# Room for the special tokens a tokenizer adds around a text; see
# ``BaseAdapter.texts_exceeding_window``.
_SPECIAL_TOKEN_MARGIN = 8

# Marks a tokenizer that could not be copied, so the copy is not retried.
_COPY_FAILED = object()


class BaseAdapter(ModelAdapter):
    """Concrete base with common defaults.

    Provides:
    - ``capabilities`` / ``dims`` properties derived from ``spec``.
    - Standard ``unload()`` driven by ``spec.unload_fields``.
    - Default ``get_preprocessor()`` returning ``CharCountPreprocessor``.
    - ``_resolve_dtype()`` mapping ``compute_precision`` string to dtype. It is the one
      precision rule, and ``half_precision_devices`` declares where an adapter keeps float32.
    - ``_check_loaded()`` guard for encode/score/extract entry points.

    Every concrete subclass must declare a class-level ``spec``.
    """

    spec: ClassVar[AdapterSpec]

    # Device prefixes on which the profile's ``compute_precision`` applies. On any other
    # device, or before a device is set, ``_resolve_dtype`` returns float32. ``None`` applies
    # the precision on every device. An adapter sets it when its model is not run in half
    # precision off those devices, so a profile's float16 or bfloat16 does not reach CPU or MPS.
    half_precision_devices: ClassVar[tuple[str, ...] | None] = None

    # Guards the lazy creation of each instance's ``_tokenizer_lock`` (below).
    # A HuggingFace *fast* tokenizer wraps a Rust object behind a ``RefCell``:
    # calling it from two threads at once — or mutating shared state like
    # ``pad_token_id`` mid-call — raises ``RuntimeError("Already borrowed")``.
    # On the managed worker path the single-threaded inference executor runs an
    # adapter's ``encode()`` (which tokenizes) while a *different* asyncio
    # thread-pool thread runs the §7.3 metering fallback
    # (``count_input_tokens`` → ``_token_counts_or_none``) for another
    # concurrent request against the *same* tokenizer object. Both sides take
    # ``_tokenizer_guard()`` so tokenizer access is serialised per adapter
    # instance and can never overlap. See issue #1800.
    _tokenizer_lock_init: ClassVar[threading.Lock] = threading.Lock()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        # Only validate classes that declare their own spec
        if "spec" not in cls.__dict__:
            return

        spec = cls.spec
        if not isinstance(spec, AdapterSpec):
            msg = f"{cls.__name__}.spec must be an AdapterSpec instance"
            raise TypeError(msg)

        if not spec.inputs:
            msg = f"{cls.__name__}.spec.inputs must be non-empty"
            raise TypeError(msg)

        if not spec.outputs:
            msg = f"{cls.__name__}.spec.outputs must be non-empty"
            raise TypeError(msg)

        # Validate output -> method consistency
        encode_outputs = {"dense", "sparse", "multivector"}
        declared_encode = encode_outputs & set(spec.outputs)
        if declared_encode and cls.encode is ModelAdapter.encode:
            msg = f"{cls.__name__} declares {declared_encode} in outputs but does not implement encode()"
            raise TypeError(msg)

        if "score" in spec.outputs:
            # BaseAdapter ships a default score_pairs() that delegates to score().
            # Treat that default as "not implemented" for validation purposes:
            # subclasses must override either score() or score_pairs() so the
            # default delegate doesn't bottom out in ModelAdapter.score().
            score_overridden = cls.score is not ModelAdapter.score
            score_pairs_overridden = cls.score_pairs not in (
                ModelAdapter.score_pairs,
                BaseAdapter.score_pairs,
            )
            if not score_overridden and not score_pairs_overridden:
                msg = f"{cls.__name__} declares 'score' in outputs but does not implement score() or score_pairs()"
                raise TypeError(msg)

        if "json" in spec.outputs and cls.extract is ModelAdapter.extract:
            msg = f"{cls.__name__} declares 'json' in outputs but does not implement extract()"
            raise TypeError(msg)

    # -- Properties derived from spec ----------------------------------------

    @property
    def capabilities(self) -> ModelCapabilities:
        # spec stores Literal tuples; cast needed because list() widens type.
        return ModelCapabilities(
            inputs=cast("Any", list(self.spec.inputs)),
            outputs=cast("Any", list(self.spec.outputs)),
        )

    @property
    def dims(self) -> ModelDims:
        return ModelDims(
            dense=self.spec.dense_dim or getattr(self, "_dense_dim", None),
            sparse=self.spec.sparse_dim or getattr(self, "_sparse_dim", None),
            multivector=self.spec.multivector_dim or getattr(self, "_multivector_dim", None),
        )

    # -- Standard lifecycle --------------------------------------------------

    def unload(self) -> None:
        """Unload model weights and free device memory.

        Iterates ``spec.unload_fields`` and sets each to ``None``, then
        runs ``gc.collect()`` and clears the device cache.
        """
        device = getattr(self, "_device", None)

        for attr in self.spec.unload_fields:
            if hasattr(self, attr):
                setattr(self, attr, None)

        self._device = None
        self._truncation_tokenizer_copy = None

        gc_heap.collect()
        if device is not None:
            import torch as _torch

            if str(device).startswith("cuda"):
                _torch.cuda.empty_cache()
            elif str(device) == "mps":
                _torch.mps.empty_cache()

    def get_preprocessor(self) -> Any:
        """Return ``CharCountPreprocessor`` for cost estimation."""
        from sie_server.core.preprocessor import CharCountPreprocessor

        return CharCountPreprocessor(
            model_name=getattr(self, "_model_name_or_path", ""),
        )

    # -- Default batched scoring ---------------------------------------------

    def score_pairs(
        self,
        queries: list[Item],
        docs: list[Item],
        *,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> ScoreOutput:
        """Default ``score_pairs()`` that batches via per-query grouping.

        Groups parallel ``(query, doc)`` pairs by ``(text, id, instruction)``
        so each unique query is encoded once and its docs are scored as a
        single ``score()`` call. Subclasses with a more efficient native
        cross-batch path (e.g. cross-encoders that pack queries and docs
        into one transformer pass) should override this.

        Per-call ``options`` are not supported by this default delegate
        (it dispatches per-query and cannot route options into ``score()``
        without subclass-specific knowledge). If ``options`` is a non-empty
        mapping, this raises ``NotImplementedError`` to surface the
        unsupported configuration; pass ``options=None`` (or ``{}``) or
        override ``score_pairs()`` with an options-aware implementation.
        """
        if options:
            msg = (
                f"{type(self).__name__}.score_pairs(): per-call options are "
                f"not supported by the default batching path "
                f"(got options={options!r}). Override score_pairs() with an "
                f"options-aware implementation."
            )
            raise NotImplementedError(msg)
        return grouped_score_pairs(self.score, queries, docs, instruction=instruction)

    # -- Tokenizer concurrency guard -----------------------------------------

    @contextmanager
    def _tokenizer_guard(self) -> Iterator[None]:
        """Serialise access to ``self._tokenizer`` across threads.

        HuggingFace fast tokenizers are not re-entrant: concurrent calls (or a
        ``pad_token_id`` swap mid-call) raise ``RuntimeError("Already
        borrowed")``. The encode/score paths tokenize on the inference-executor
        thread while the metering fallback tokenizes on an asyncio thread-pool
        thread for a *different* concurrent request; wrapping both in this lock
        prevents the collision. The lock is created lazily (adapters set
        ``self._tokenizer`` in their own ``__init__``/``load`` and don't all
        call ``super().__init__``) under a class-level lock so two threads
        cannot race to build it. See issue #1800.
        """
        lock = getattr(self, "_tokenizer_lock", None)
        if lock is None:
            with BaseAdapter._tokenizer_lock_init:
                lock = getattr(self, "_tokenizer_lock", None)
                if lock is None:
                    lock = threading.Lock()
                    self._tokenizer_lock = lock
        with lock:
            yield

    # -- Unit-meter token counting (§7.3) ------------------------------------

    def _metering_tokenizer(self) -> Any | None:
        """Return this adapter's in-process HF tokenizer for authoritative
        token counting, or ``None`` when it has none (server-backed adapters
        like SGLang, image/audio adapters).

        Every in-tree text adapter stores its tokenizer as ``self._tokenizer``;
        image-text adapters (CLIP/SigLIP) instead keep it inside their
        ``self._processor`` (a ``CLIPProcessor`` / ``SiglipProcessor``), which
        bundles the image processor and the text tokenizer. Falling back to
        ``processor.tokenizer`` here lets those adapters surface real §7.3 text
        counts through the shared hook — otherwise CLIP/SigLIP TEXT bills
        nothing, since its internal tokenization bypasses the pipeline's
        preprocessor counts. Adapters that keep the tokenizer elsewhere
        override this hook rather than re-implementing the counting logic.
        """
        tokenizer = getattr(self, "_tokenizer", None)
        if tokenizer is not None:
            return tokenizer
        processor = getattr(self, "_processor", None)
        if processor is not None:
            return getattr(processor, "tokenizer", None)
        return None

    def _metering_max_length(self) -> int | None:
        """Resolve the truncation cap for token counting from the adapter's
        configured max sequence length (``_max_seq_length`` / ``_max_length``).

        ``None`` means "no cap" — count the full tokenizer length.
        """
        for attr in ("_max_seq_length", "_max_length"):
            value = getattr(self, attr, None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
        # Processor-tokenizer adapters (CLIP/SigLIP) declare no
        # ``_max_seq_length``; cap at the tokenizer's own ``model_max_length``
        # so a long text counts exactly where the forward pass truncates it
        # (CLIP 77, SigLIP 64) rather than over-billing beyond the context
        # window. Consulted ONLY when the adapter has no dedicated
        # ``_tokenizer`` (it does have a ``_processor``), so every existing
        # ``_tokenizer``-based emitter keeps its exact behaviour.
        if getattr(self, "_tokenizer", None) is None and getattr(self, "_processor", None) is not None:
            tokenizer = self._metering_tokenizer()
            model_max = getattr(tokenizer, "model_max_length", None)
            if isinstance(model_max, int) and not isinstance(model_max, bool) and 0 < model_max <= 100_000:
                return model_max
        return None

    def count_input_tokens(self, items: list[Item]) -> list[int] | None:
        """Real per-item input-token counts via this adapter's own tokenizer.

        Tokenizes each item's text with the same subword vocabulary the forward
        pass uses and returns the per-item ``len(input_ids)`` (special tokens
        included) — the identical ground-truth basis the encode preprocessor
        records for pipeline-tokenized adapters (§P3.5). Best-effort: returns
        ``None`` (no count, never an estimate presented as a count) when
        there is no in-process tokenizer, any item is non-text, or the tokenizer
        raises. Never raises — metering must not fail inference.
        """
        tokenizer = self._metering_tokenizer()
        if tokenizer is None:
            return None
        texts: list[str] = []
        for item in items:
            text = getattr(item, "text", None)
            if not isinstance(text, str):
                return None
            texts.append(text)
        if not texts:
            return []
        # Serialise against the encode/score tokenization running on the
        # inference-executor thread — a bare fast tokenizer raises ``Already
        # borrowed`` when re-tokenized concurrently (#1800).
        with self._tokenizer_guard():
            return self._token_counts_or_none(tokenizer, texts, expected_len=len(items))

    def count_pair_input_tokens(
        self,
        query: Item,
        docs: list[Item],
        *,
        instruction: str | None = None,
    ) -> list[int] | None:
        """Real per-pair input-token counts for reranker metering (§7.3).

        Tokenizes each ``(query, doc)`` pair jointly (query and doc packed into
        one sequence with the model's separators, mirroring the cross-encoder
        forward pass), applying ``instruction`` to the query the same way the
        adapter does. Best-effort with the same ``None`` contract as
        :meth:`count_input_tokens`.
        """
        tokenizer = self._metering_tokenizer()
        if tokenizer is None:
            return None
        query_text = getattr(query, "text", None)
        if not isinstance(query_text, str):
            return None
        if instruction is not None:
            query_text = f"{instruction} {query_text}"
        doc_texts: list[str] = []
        for doc in docs:
            doc_text = getattr(doc, "text", None)
            if not isinstance(doc_text, str):
                return None
            doc_texts.append(doc_text)
        if not doc_texts:
            return []
        # Serialise against the encode/score tokenization on the inference
        # thread (#1800), same as ``count_input_tokens``.
        with self._tokenizer_guard():
            return self._token_counts_or_none(
                tokenizer,
                [query_text] * len(doc_texts),
                doc_texts,
                expected_len=len(docs),
            )

    # -- Input-window overflow detection --------------------------------------

    def _truncation_tokenizer(self) -> Any | None:
        """Tokenizer used to tell whether a text exceeded the input window.

        Defaults to the metering tokenizer. Adapters whose tokenizer lives
        elsewhere (for example inside a wrapped library model) override this
        hook instead of the metering one, so detection never changes billing.
        """
        return self._metering_tokenizer()

    def _truncation_max_length(self) -> int | None:
        """Token window the forward pass cuts every text to, or ``None``.

        Defaults to the adapter's declared ``_max_seq_length``. Unlike the
        metering cap it does not fall back to the processor tokenizer's
        ``model_max_length``: several adapters call their processor without
        truncation and read a longer text whole. Override it when the adapter
        cuts somewhere else, and return ``None`` when it does not cut at all.
        When queries and documents have different limits, return the larger one.
        """
        value = getattr(self, "_max_seq_length", None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        return None

    def _text_for_tokenizer(self, text: str) -> str:
        """Apply the changes the forward pass makes to a text before tokenizing it.

        Identity by default. An adapter that lowercases or strips its input
        overrides this, so a text that only fits after that change is not
        reported as cut. Templates and instructions do not belong here.
        """
        return text

    def input_window(self) -> int | None:
        """Public view of :meth:`_truncation_max_length` for the encode pipeline."""
        return self._truncation_max_length()

    def texts_exceeding_window(self, texts: list[str]) -> list[bool] | None:
        """Return, per text, whether it alone tokenizes past the input window.

        The text is tokenized with the adapter's own tokenizer, special tokens
        included, capped one token past the window, so a ``True`` means the
        forward pass (which truncates at the window) dropped part of it. A
        query or document template applied by the adapter only adds tokens,
        so this never reports ``True`` for a text the model read whole.

        Tokenizes a private copy of the tokenizer: a fast tokenizer must not
        be called from two threads at once, and not every adapter's encode
        path takes ``_tokenizer_guard()``.

        Best-effort: ``None`` when there is no tokenizer or window, or when a
        hook or the tokenizer raises. Never raises.
        """
        if not texts:
            return []
        try:
            window = self._truncation_max_length()
            if window is None:
                return None
            flags = [False] * len(texts)
            # A token covers at least one UTF-8 byte in practice, so a text
            # with fewer bytes than the window, less a margin for special
            # tokens, needs no tokenizer. A tokenizer that expands its input
            # can break that rule, which only leaves a cut unreported.
            prepared = [self._text_for_tokenizer(text) for text in texts]
            candidates = [
                index
                for index, text in enumerate(prepared)
                if len(text.encode("utf-8", "surrogatepass")) + _SPECIAL_TOKEN_MARGIN > window
            ]
            if not candidates:
                return flags
            tokenizer = self._private_truncation_tokenizer()
            if tokenizer is None:
                return None
            with self._truncation_tokenizer_lock:
                encoded = tokenizer([prepared[index] for index in candidates], truncation=True, max_length=window + 1)
            for index, ids in zip(candidates, encoded["input_ids"], strict=True):
                flags[index] = len(ids) > window
        except Exception:  # noqa: BLE001 - a missing signal must never fail inference
            logger.debug("input window check failed for %s", type(self).__name__, exc_info=True)
            return None
        return flags

    def _private_truncation_tokenizer(self) -> Any | None:
        """Lazily build and cache a private copy of the truncation tokenizer.

        Copied at most once per loaded adapter: a failed copy is remembered
        too, until :meth:`unload`.
        """
        cached = getattr(self, "_truncation_tokenizer_copy", None)
        if cached is None:
            source = self._truncation_tokenizer()
            if source is None:
                return None
            # Copying reads the shared tokenizer, so it takes the same guard
            # as metering. Concurrent first callers wait here and find the copy.
            with self._tokenizer_guard():
                cached = getattr(self, "_truncation_tokenizer_copy", None)
                if cached is None:
                    try:
                        cached = copy.deepcopy(source)
                    except Exception:  # noqa: BLE001 - detection is optional
                        logger.debug("cannot copy tokenizer for %s", type(self).__name__, exc_info=True)
                        cached = _COPY_FAILED
                    self._truncation_tokenizer_lock = threading.Lock()
                    self._truncation_tokenizer_copy = cached
        return None if cached is _COPY_FAILED else cached

    def _token_counts_or_none(
        self,
        tokenizer: Any,
        text_or_pairs: list[str],
        text_pair: list[str] | None = None,
        *,
        expected_len: int,
    ) -> list[int] | None:
        """Run ``tokenizer`` over texts (or joint text/text_pair) and return the
        per-entry ``len(input_ids)``; ``None`` on any quirk so a malformed count
        is never mis-attributed.
        """
        # NOTE: callers that already hold ``_tokenizer_guard()`` (e.g. CLIP /
        # SigLIP ``_encode_texts`` serialise the whole tokenize-then-count block
        # under their own ``_tokenizer_lock``) invoke this helper directly, so it
        # must NOT re-acquire the guard — the lock is non-reentrant and would
        # deadlock. Serialisation for the standalone metering path is applied at
        # the ``count_input_tokens`` / ``count_pair_input_tokens`` entry points
        # instead. See issue #1800.
        max_length = self._metering_max_length()
        try:
            if text_pair is not None:
                encoded = tokenizer(text_or_pairs, text_pair, truncation=max_length is not None, max_length=max_length)
            else:
                encoded = tokenizer(text_or_pairs, truncation=max_length is not None, max_length=max_length)
            counts = [len(ids) for ids in encoded["input_ids"]]
        except Exception:  # noqa: BLE001 — metering must never fail inference
            return None
        if len(counts) != expected_len:
            return None
        if not all(isinstance(count, int) and not isinstance(count, bool) for count in counts):
            return None
        return counts

    # -- Shared helpers ------------------------------------------------------

    def _check_loaded(self) -> None:
        """Raise ``RuntimeError`` if the model is not loaded."""
        if getattr(self, "_model", None) is None:
            raise RuntimeError(ERR_NOT_LOADED)

    def _resolve_dtype(self) -> torch.dtype:
        """Map ``self._compute_precision`` to a ``torch.dtype``, float32 off ``half_precision_devices``."""
        import torch as _torch

        devices = type(self).half_precision_devices
        if devices is not None and not str(getattr(self, "_device", None) or "").startswith(devices):
            return _torch.float32
        dtype_map: dict[str, torch.dtype] = {
            "float16": _torch.float16,
            "bfloat16": _torch.bfloat16,
            "float32": _torch.float32,
        }
        return dtype_map.get(
            getattr(self, "_compute_precision", "float16"),
            _torch.float16,
        )
