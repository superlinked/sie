"""Reuse the token masks and the grammar builds of SGLang's Outlines backend.

SGLang's Outlines backend builds a request's token mask anew for every output
token: it turns the ids of all tokens the grammar allows into a Python list and
copies them to the GPU. Inside a JSON string almost the whole vocabulary is
allowed, so on a 248,000-token vocabulary one mask takes tens of milliseconds
of one CPU core. The scheduler builds the masks of a batch one after another,
which caps the output rate of all grammar requests together.

A grammar state always allows the same tokens, and requests with the same
grammar share one guide. The hook keeps each mask on the device after its first
use, up to ``MAX_MASK_BYTES`` in total, and drops the least recently used first.

SGLang also starts a grammar build for each request that arrives before the
first build of the same schema is done, and the builds compete for the CPU. The
hook starts one build and gives every request its own copy of the grammar.

SGLang stops waiting for a build after about 50 seconds and then refuses the
schema until the engine restarts, although the build goes on. The hook keeps a
grammar that is ready within ``MAX_BUILD_S``, so that a later request can use
it, and refuses the schema only when the build takes longer than that.

Only an SGLang child that runs the Outlines backend opts into this hook. It
waits for the engine's normal import of that backend.
"""

from __future__ import annotations

import builtins
import sys
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from functools import wraps
from types import ModuleType
from typing import Any

MAX_MASK_BYTES = 128 * 1024 * 1024
# The time limit also bounds the host memory of one kept grammar, which grows with the build time.
MAX_BUILD_S = 300.0
# How long a schema stays refused after a build that took longer.
REFUSAL_S = 600.0
BUILD_TIMED_OUT = "Grammar preprocessing timed out"
BUILD_TOO_LONG = "the grammar build takes too long"

_OUTLINES_MODULE = "sglang.srt.constrained.outlines_backend"
_CLASS_MARKER = "_sie_outlines_mask_reuse"
_IMPORT_MARKER = "_sie_outlines_mask_reuse_deferred"


def _own_grammar(build: Future[Any], require_reasoning: bool) -> Future[Any]:
    """Return a future of one request's grammar, which the request may cancel."""
    own: Future[Any] = Future()

    def finish(done: Future[Any]) -> None:
        if not own.set_running_or_notify_cancel():
            return
        try:
            grammar = done.result().copy()
            grammar.maybe_init_reasoning(require_reasoning)
        except BaseException as exc:  # noqa: BLE001 - the waiting request raises it
            own.set_exception(exc)
        else:
            own.set_result(grammar)

    build.add_done_callback(finish)
    return own


def _share_grammar_builds(backend_class: Any, invalid_grammar: Any) -> None:
    original_get = backend_class.get_cached_or_future_value
    original_set = backend_class.set_cache

    @wraps(original_get)
    def get_cached_or_future_value(self: Any, key: tuple[str, str], require_reasoning: bool) -> tuple[Any, bool]:
        builds: dict[tuple[str, str], tuple[Future[Any], float]] = self.__dict__.setdefault("_sie_grammar_builds", {})
        refused_until: dict[tuple[str, str], float] = self.__dict__.setdefault("_sie_refused_grammars", {})
        now = time.monotonic()
        running = None if self.cache.get(key) else builds.get(key)
        if running is not None:
            build, started = running
            if now - started > MAX_BUILD_S:
                return invalid_grammar(BUILD_TOO_LONG), True
            return _own_grammar(build, require_reasoning), False
        if not self.cache.get(key) and now < refused_until.get(key, now):
            return invalid_grammar(BUILD_TOO_LONG), True
        build, cache_hit = original_get(self, key, require_reasoning)
        if cache_hit:
            return build, True

        def keep(done: Future[Any]) -> None:
            if done.exception() is None:
                finished = time.monotonic()
                if finished - now > MAX_BUILD_S:
                    refused_until[key] = finished + REFUSAL_S
                else:
                    self.cache.setdefault(key, done.result().copy())
            builds.pop(key, None)

        builds[key] = build, now
        build.add_done_callback(keep)
        return _own_grammar(build, require_reasoning), False

    @wraps(original_set)
    def set_cache(self: Any, key: tuple[str, str], value: Any) -> None:
        if isinstance(value, invalid_grammar) and value.error_message == BUILD_TIMED_OUT:
            return
        original_set(self, key, value)

    backend_class.get_cached_or_future_value = get_cached_or_future_value
    backend_class.set_cache = set_cache


def _patch_outlines_module(module: ModuleType) -> None:
    grammar_class = getattr(module, "OutlinesGrammar", None)
    if grammar_class is None:
        raise RuntimeError(f"{_OUTLINES_MODULE} does not expose OutlinesGrammar")
    if getattr(grammar_class, _CLASS_MARKER, False):
        return
    original_fill = grammar_class.fill_vocab_mask
    masks: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
    held_bytes = 0

    @wraps(original_fill)
    def fill_vocab_mask(self: Any, vocab_mask: Any, idx: int) -> None:
        nonlocal held_bytes
        row = vocab_mask[idx]
        key = (self.guide, self.state, row.device, row.numel())
        mask = masks.get(key)
        if mask is not None:
            masks.move_to_end(key)
            row.copy_(mask)
            return
        original_fill(self, vocab_mask, idx)
        masks[key] = row.clone()
        held_bytes += row.numel() * row.element_size()
        while held_bytes > MAX_MASK_BYTES:
            _, dropped = masks.popitem(last=False)
            held_bytes -= dropped.numel() * dropped.element_size()

    grammar_class.fill_vocab_mask = fill_vocab_mask
    _share_grammar_builds(module.BaseGrammarBackend, module.InvalidGrammarObject)
    setattr(grammar_class, _CLASS_MARKER, True)


def install_outlines_mask_reuse() -> None:
    """Patch SGLang's Outlines grammar class now, or as soon as it is imported."""
    loaded = sys.modules.get(_OUTLINES_MODULE)
    if isinstance(loaded, ModuleType) and hasattr(loaded, "OutlinesGrammar"):
        _patch_outlines_module(loaded)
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
        loaded_module = sys.modules.get(_OUTLINES_MODULE)
        if not isinstance(loaded_module, ModuleType) or not hasattr(loaded_module, "OutlinesGrammar"):
            return module
        try:
            _patch_outlines_module(loaded_module)
        finally:
            if builtins.__import__ is deferred_import:
                setattr(builtins, "__import__", current_import)  # noqa: B010
        return module

    setattr(deferred_import, _IMPORT_MARKER, True)
    setattr(builtins, "__import__", deferred_import)  # noqa: B010
