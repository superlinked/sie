"""Let llguidance enforce JSON schemas on SGLang's XGrammar backend.

XGrammar cannot write a quotation mark or a line break in a JSON string with
``minLength`` or ``maxLength`` and lets raw control characters through there
(mlc-ai/xgrammar#800). It also mixes up objects that differ only in a property
called ``title``, ``description`` or another annotation name.

A schema that llguidance cannot compile still goes to XGrammar, and so does
every other kind of grammar: patterns, EBNF and structural tags. llguidance
reads only fast tokenizers, so XGrammar enforces every schema of a model that
comes with a slow one.

Two rules of XGrammar's JSON grammars are kept. An object that lists its
properties takes no others unless its schema allows them, and
``SIE_SGLANG_JSON_NUMBER_MAX_DIGITS`` bounds the digit runs of numbers.

Only an SGLang child that runs the XGrammar backend opts into this hook. It
waits for the engine's normal import of that backend.
"""

from __future__ import annotations

import builtins
import copy
import importlib
import inspect
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import wraps
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)

_XGRAMMAR_MODULE = "sglang.srt.constrained.xgrammar_backend"
_LLGUIDANCE_MODULE = "sglang.srt.constrained.llguidance_backend"
_CLASS_MARKER = "_sie_llguidance_json"
_IMPORT_MARKER = "_sie_llguidance_json_deferred"
_MAX_DIGITS_ENV = "SIE_SGLANG_JSON_NUMBER_MAX_DIGITS"

_OPTIONS = {"lenient": True, "coerce_one_of": True}
# The values of these keywords are data, not schemas.
_LITERALS = frozenset({"const", "default", "enum", "examples", "required"})
# The keys of these keywords' values are names, not keywords.
_NAMED = frozenset({"$defs", "definitions", "dependentSchemas", "patternProperties", "properties"})
_COMBINING = frozenset({"allOf", "anyOf", "oneOf"})


def _subschemas(schema: Any) -> Iterator[dict[str, Any]]:
    if isinstance(schema, list):
        for item in schema:
            yield from _subschemas(item)
    elif isinstance(schema, dict):
        yield schema
        for key, value in schema.items():
            if key in _NAMED and isinstance(value, dict):
                yield from _subschemas(list(value.values()))
            elif key not in _LITERALS:
                yield from _subschemas(value)


def close_objects(schema: Any) -> Any:
    """Return ``schema`` with every object that lists its properties closed to others.

    A schema that merges objects stays as it is, because a closed part would refuse the properties of the others.
    """
    if any(
        "allOf" in node or ("properties" in node and not _COMBINING.isdisjoint(node)) for node in _subschemas(schema)
    ):
        return schema
    schema = copy.deepcopy(schema)
    for node in list(_subschemas(schema)):
        if "properties" in node:
            node.setdefault("additionalProperties", False)
    return schema


def _inside_text(answer: bytes) -> bool:
    """Whether ``answer``, the start of a JSON document, ends inside a string."""
    return re.sub(rb"\\.", b"", answer, flags=re.DOTALL).count(b'"') % 2 == 1


class _DigitBound:
    """Close a JSON number once one of its digit runs has ``limit`` digits."""

    def __init__(self, tokenizer: Any, vocab_size: int, limit: int, decode: Callable[[list[int]], bytes]) -> None:
        import torch

        self._limit = limit
        self._decode = decode
        # Token -> the digits it ends with, and whether it is nothing else.
        self._digits: dict[int, tuple[int, bool]] = {}
        starts = torch.zeros(vocab_size, dtype=torch.bool)
        for text, token in tokenizer.get_vocab().items():
            if token < vocab_size and (ending := re.search(r"[0-9]+\Z", text)):
                self._digits[token] = (len(ending[0]), ending[0] == text)
            if token < vocab_size and re.match(r"[0-9]", text):
                starts[token] = True
        words = torch.nn.functional.pad(starts, (0, -vocab_size % 32)).view(-1, 32).long()
        packed = (words << torch.arange(32)).sum(dim=1)
        self._others = ~torch.where(packed >= 1 << 31, packed - (1 << 32), packed).int()

    def apply(self, tokens: list[int], row: Any) -> None:
        run = 0
        for token in reversed(tokens):
            count, only_digits = self._digits.get(token, (0, False))
            run += count
            if not only_digits or run >= self._limit:
                break
        if run < self._limit or _inside_text(self._decode(tokens)):
            return
        others = row & self._others
        if others.any():
            row.copy_(others)


def _json_grammar_class(xgrammar: Any, llguidance: Any) -> Any:
    class LLGuidanceJsonGrammar(llguidance.GuidanceGrammar):
        """An llguidance grammar for a batch whose other grammars are XGrammar's."""

        # SGLang 0.5.10's llguidance grammar hands out the mask of the last step again, without a reset.
        allocate_vocab_mask = xgrammar.XGrammarGrammar.allocate_vocab_mask
        apply_vocab_mask = xgrammar.XGrammarGrammar.apply_vocab_mask

        def __init__(self, tokenizer: Any, grammar: str, digits: _DigitBound | None) -> None:
            super().__init__(tokenizer, grammar)
            self._sie_digits = digits
            self._sie_tokens: list[int] = []

        def accept_token(self, token: int) -> None:
            if self.finished:
                return
            super().accept_token(token)
            self._sie_tokens.append(token)

        def rollback(self, num_tokens: int) -> None:
            if num_tokens > 0:
                super().rollback(num_tokens)
                del self._sie_tokens[-num_tokens:]

        def _bound_digits(self, vocab_mask: Any, idx: int) -> None:
            if self._sie_digits is not None:
                self._sie_digits.apply(self._sie_tokens, vocab_mask[idx])

        def fill_vocab_mask(self, vocab_mask: Any, idx: int) -> None:
            super().fill_vocab_mask(vocab_mask, idx)
            self._bound_digits(vocab_mask, idx)

        @staticmethod
        def fill_vocab_mask_batched(entries: Any, vocab_mask: Any) -> None:
            llguidance.GuidanceGrammar.fill_vocab_mask_batched(entries, vocab_mask)
            for entry in entries:
                if isinstance(entry.grammar, LLGuidanceJsonGrammar):
                    entry.grammar._bound_digits(vocab_mask, entry.row)

        def copy(self) -> Any:
            grammar = copy.copy(self)
            grammar.ll_matcher = self.ll_matcher.deep_copy()
            grammar._sie_tokens = list(self._sie_tokens)
            return grammar

    return LLGuidanceJsonGrammar


def _patch_xgrammar_module(module: Any) -> None:
    backend_class = getattr(module, "XGrammarGrammarBackend", None)
    if backend_class is None or not hasattr(module, "XGrammarGrammar"):
        raise RuntimeError(f"{_XGRAMMAR_MODULE} does not expose XGrammarGrammarBackend and XGrammarGrammar")
    if getattr(backend_class, _CLASS_MARKER, False):
        return
    # Set first: the import below runs through the deferred import hook again.
    setattr(backend_class, _CLASS_MARKER, True)
    llguidance: Any = importlib.import_module(_LLGUIDANCE_MODULE)
    grammar_class = _json_grammar_class(module, llguidance)
    takes_stop_tokens = "eos_token_ids" in inspect.signature(llguidance.GuidanceBackend).parameters
    original_init = backend_class.__init__
    original_dispatch = backend_class.dispatch_json

    @wraps(original_init)
    def init(
        self: Any, tokenizer: Any, vocab_size: int, model_eos_token_ids: Any = None, *args: Any, **kwargs: Any
    ) -> None:
        original_init(self, tokenizer, vocab_size, model_eos_token_ids, *args, **kwargs)
        stop_tokens = {"eos_token_ids": model_eos_token_ids} if takes_stop_tokens else {}
        self._sie_tokenizer = None
        try:
            backend = llguidance.GuidanceBackend(tokenizer, n_vocab=vocab_size, **stop_tokens)
        except ValueError as error:
            logger.warning("llguidance cannot read this tokenizer, XGrammar enforces the JSON schemas: %s", error)
            return
        self._sie_tokenizer = backend.llguidance_tokenizer
        limit = os.environ.get(_MAX_DIGITS_ENV)
        decode = self._sie_tokenizer.decode_bytes
        self._sie_digits = _DigitBound(tokenizer, vocab_size, int(limit), decode) if limit else None

    @wraps(original_dispatch)
    def dispatch_json(self: Any, key_string: str) -> Any:
        if self._sie_tokenizer is None:
            return original_dispatch(self, key_string)
        try:
            schema = json.dumps(close_objects(json.loads(key_string)))
            grammar = llguidance.LLMatcher.grammar_from_json_schema(
                schema, defaults={**_OPTIONS, "whitespace_flexible": self.any_whitespace}
            )
            return grammar_class(self._sie_tokenizer, grammar, self._sie_digits)
        except Exception as error:  # noqa: BLE001 - XGrammar decides about what llguidance cannot read
            logger.warning("llguidance cannot compile a JSON schema, XGrammar does: %s", type(error).__name__)
            return original_dispatch(self, key_string)

    backend_class.__init__ = init
    backend_class.dispatch_json = dispatch_json


def install_llguidance_json() -> None:
    """Patch SGLang's XGrammar backend now, or as soon as it is imported."""
    loaded = sys.modules.get(_XGRAMMAR_MODULE)
    if isinstance(loaded, ModuleType) and hasattr(loaded, "XGrammarGrammarBackend"):
        _patch_xgrammar_module(loaded)
        return

    current_import = builtins.__import__
    if getattr(current_import, _IMPORT_MARKER, False):
        return

    def deferred_import(
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] | None = (),
        level: int = 0,
    ) -> ModuleType:
        module = current_import(name, globals, locals, fromlist, level)
        loaded_module = sys.modules.get(_XGRAMMAR_MODULE)
        if not isinstance(loaded_module, ModuleType) or not hasattr(loaded_module, "XGrammarGrammarBackend"):
            return module
        try:
            _patch_xgrammar_module(loaded_module)
        finally:
            if builtins.__import__ is deferred_import:
                setattr(builtins, "__import__", current_import)  # noqa: B010
        return module

    setattr(deferred_import, _IMPORT_MARKER, True)
    setattr(builtins, "__import__", deferred_import)  # noqa: B010
