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

Only an SGLang child that runs the Outlines backend opts into this hook. It
waits for the engine's normal import of that backend.
"""

from __future__ import annotations

import builtins
import sys
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from functools import wraps
from types import ModuleType
from typing import Any

MAX_MASK_BYTES = 128 * 1024 * 1024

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


def _share_grammar_builds(backend_class: Any) -> None:
    original_get = backend_class.get_cached_or_future_value

    @wraps(original_get)
    def get_cached_or_future_value(self: Any, key: tuple[str, str], require_reasoning: bool) -> tuple[Any, bool]:
        builds: dict[tuple[str, str], Future[Any]] = self.__dict__.setdefault("_sie_grammar_builds", {})
        build = None if self.cache.get(key) else builds.get(key)
        if build is None:
            value, cache_hit = original_get(self, key, require_reasoning)
            if cache_hit:
                return value, True
            build = builds[key] = value
            build.add_done_callback(lambda _: builds.pop(key, None))
        return _own_grammar(build, require_reasoning), False

    backend_class.get_cached_or_future_value = get_cached_or_future_value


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
    _share_grammar_builds(module.BaseGrammarBackend)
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
