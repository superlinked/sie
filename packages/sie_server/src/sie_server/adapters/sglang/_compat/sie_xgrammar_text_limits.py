"""Keep quotation marks and line breaks in length-limited text under XGrammar.

XGrammar compiles a JSON string that has ``minLength`` or ``maxLength`` to a
rule without escapes: the model cannot write a quotation mark, a line break or
a backslash, and it can write raw control characters, which JSON forbids
(mlc-ai/xgrammar#800, every release up to 0.2.9). A string without a length
limit gets the right rule.

This hook gives XGrammar the schema without those limits and lets llguidance,
which every SGLang bundle contains, check the limits beside it. A token is
allowed only when both allow it. llguidance gets the schema without its other
constraints, because the two libraries read some of them differently: XGrammar
alone decides about those, as it does without this hook. A schema without text
limits, or one llguidance cannot compile, goes to XGrammar alone and unchanged.

Structural tags, which carry the grammars of some tool calls, are not covered.

Only an SGLang child that runs the XGrammar backend opts into this hook. It
waits for the engine's normal import of that backend.
"""

from __future__ import annotations

import builtins
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)

_XGRAMMAR_MODULE = "sglang.srt.constrained.xgrammar_backend"
_CLASS_MARKER = "_sie_xgrammar_text_limits"
_IMPORT_MARKER = "_sie_xgrammar_text_limits_deferred"

_LIMITS = frozenset({"minLength", "maxLength"})
# Constraints that say nothing about the length of a text. Dropping one only allows more.
_OTHER_CONSTRAINTS = frozenset(
    {
        "contains",
        "dependencies",
        "dependentRequired",
        "dependentSchemas",
        "else",
        "exclusiveMaximum",
        "exclusiveMinimum",
        "format",
        "if",
        "maxContains",
        "maxItems",
        "maxProperties",
        "maximum",
        "minContains",
        "minItems",
        "minProperties",
        "minimum",
        "multipleOf",
        "not",
        "pattern",
        "propertyNames",
        "required",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
        "uniqueItems",
    }
)
# The values of these keywords are data, not schemas.
_LITERALS = frozenset({"const", "default", "enum", "examples", "required"})
# The keys of these keywords' values are names, not keywords.
_NAMED = frozenset({"$defs", "definitions", "dependentSchemas", "patternProperties", "properties"})
_LLGUIDANCE_OPTIONS = {"whitespace_flexible": True, "lenient": True, "coerce_one_of": True}


def _without(schema: Any, drop: Callable[[str, Any], bool]) -> Any:
    """Return ``schema`` without the keywords for which ``drop`` is true."""
    if isinstance(schema, list):
        return [_without(item, drop) for item in schema]
    if not isinstance(schema, dict):
        return schema
    kept = {}
    for key, value in schema.items():
        if drop(key, value):
            continue
        if key in _LITERALS:
            kept[key] = value
        elif key in _NAMED and isinstance(value, dict):
            kept[key] = {name: _without(child, drop) for name, child in value.items()}
        else:
            kept[key] = _without(value, drop)
    return kept


def without_text_limits(schema: Any) -> Any:
    """Return ``schema`` without ``minLength`` and ``maxLength``.

    A limit that is not a non-negative integer stays, so that XGrammar still refuses the schema.
    """
    return _without(schema, lambda key, value: key in _LIMITS and type(value) is int and value >= 0)


def without_other_constraints(schema: Any) -> Any:
    """Return the structure of ``schema`` with its text limits, and without its other constraints."""
    return _without(schema, lambda key, _: key in _OTHER_CONSTRAINTS)


def _limited_grammar_class(grammar_class: Any) -> Any:
    import torch
    from llguidance.torch import fill_next_token_bitmask  # ty: ignore[unresolved-import]

    class LimitedXGrammarGrammar(grammar_class):
        """An XGrammar grammar whose tokens llguidance also has to allow."""

        def __init__(self, grammar: Any, limits: Any) -> None:
            self.__dict__.update(grammar.__dict__)
            self._sie_limits = limits
            self._sie_stop_ids = frozenset(self.matcher.stop_token_ids)

        def _reads(self, token: int) -> bool:
            return self._sie_limits is not None and token not in self._sie_stop_ids

        def accept_token(self, token: int) -> None:
            if self.is_terminated():
                return
            reads = self._reads(token)
            if reads and self._sie_limits.validate_tokens([token]) == 0:
                raise ValueError(f"Tokens not accepted: {token}\nKey string: {self.key_string}")
            super().accept_token(token)
            if reads:
                self._sie_limits.consume_token(token)

        def try_accept_tokens(self, tokens: list[int]) -> bool:
            read = [token for token in tokens if self._reads(token)]
            if read and self._sie_limits.validate_tokens(read) != len(read):
                return False
            # XGrammar rolls itself back when it rejects a later token; llguidance has read none of them yet.
            limits, self._sie_limits = self._sie_limits, None
            try:
                accepted = super().try_accept_tokens(tokens)
            finally:
                self._sie_limits = limits
            if accepted:
                for token in read:
                    limits.consume_token(token)
            return accepted

        def rollback(self, k: int) -> None:
            if k <= 0:
                return
            read = sum(self._reads(token) for token in self.accepted_tokens[-k:])
            super().rollback(k)
            if read:
                self._sie_limits.rollback(read)

        def fill_vocab_mask(self, vocab_mask: Any, idx: int) -> None:
            super().fill_vocab_mask(vocab_mask, idx)
            if self._sie_limits is None or self.is_terminated():
                return
            row = vocab_mask[idx]
            allowed = torch.zeros((1, row.numel()), dtype=row.dtype)
            fill_next_token_bitmask(self._sie_limits, allowed, 0)
            if self._sie_limits.is_accepting():
                for token in self._sie_stop_ids:
                    bit = 1 << (token % 32)
                    allowed[0, token // 32] |= bit if bit < 1 << 31 else bit - (1 << 32)
            both = row & allowed[0]
            if both.any():
                row.copy_(both)
                return
            logger.warning("The text limits of a JSON schema leave no token; the limits are dropped for this answer")
            self._sie_limits = None

        def copy(self) -> Any:
            limits = self._sie_limits
            return type(self)(super().copy(), None if limits is None else limits.deep_copy())

    return LimitedXGrammarGrammar


def _patch_xgrammar_module(module: ModuleType) -> None:
    backend_class = getattr(module, "XGrammarGrammarBackend", None)
    grammar_class = getattr(module, "XGrammarGrammar", None)
    if backend_class is None or grammar_class is None:
        raise RuntimeError(f"{_XGRAMMAR_MODULE} does not expose XGrammarGrammarBackend and XGrammarGrammar")
    if getattr(backend_class, _CLASS_MARKER, False):
        return
    # Set first: the imports below run through the deferred import hook again.
    setattr(backend_class, _CLASS_MARKER, True)
    from llguidance import LLMatcher  # ty: ignore[unresolved-import]
    from llguidance.hf import from_tokenizer  # ty: ignore[unresolved-import]

    invalid_grammar: Any = module.InvalidGrammarObject  # ty: ignore[unresolved-attribute]
    limited_class = _limited_grammar_class(grammar_class)
    original_init = backend_class.__init__
    original_dispatch = backend_class.dispatch_json

    def compile_limits(self: Any, schema: Any) -> Any:
        grammar = LLMatcher.grammar_from_json_schema(
            json.dumps(without_other_constraints(schema)), defaults=_LLGUIDANCE_OPTIONS
        )
        matcher = LLMatcher(self._sie_tokenizer, grammar)
        if matcher.is_error():
            raise ValueError(matcher.get_error())
        return matcher

    @wraps(original_init)
    def init(self: Any, tokenizer: Any, vocab_size: int, *args: Any, **kwargs: Any) -> None:
        original_init(self, tokenizer, vocab_size, *args, **kwargs)
        self._sie_tokenizer = from_tokenizer(tokenizer, vocab_size)
        # The first grammar pays llguidance's one-time setup.
        compile_limits(self, {"type": "string", "maxLength": 1})

    @wraps(original_dispatch)
    def dispatch_json(self: Any, key_string: str) -> Any:
        try:
            schema = json.loads(key_string)
        except ValueError:
            return original_dispatch(self, key_string)
        unlimited = without_text_limits(schema)
        if unlimited == schema:
            return original_dispatch(self, key_string)
        try:
            limits = compile_limits(self, schema)
        except Exception as error:  # noqa: BLE001 - XGrammar alone decides about a schema llguidance cannot read
            logger.warning("llguidance cannot check the text limits of a JSON schema: %s", type(error).__name__)
            return original_dispatch(self, key_string)
        grammar = original_dispatch(self, json.dumps(unlimited))
        if isinstance(grammar, invalid_grammar):
            return original_dispatch(self, key_string)
        return limited_class(grammar, limits)

    backend_class.__init__ = init
    backend_class.dispatch_json = dispatch_json


def install_xgrammar_text_limits() -> None:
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
