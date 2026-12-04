"""Keep the long-lived heap of a serving process out of the cyclic garbage collector.

A loaded server holds hundreds of thousands of long-lived objects (framework modules,
tokenizers, model state). Every full collection walks all of them; under request load that
is a pause of 100 ms or more every few seconds, while the objects a request creates are
freed by reference counting. ``sie-server serve`` therefore freezes the heap after each
successful model load and warm-up (``SIE_GC_FREEZE=0`` turns this off).

Nothing that is being torn down may end up frozen, or it would outlive the automatic
collections that should reclaim it. So the heap is frozen only by :func:`freeze`, after a
successful load and never while a release is in flight (:func:`releasing`), and every
release (an unload, a failed load, OOM recovery, a LoRA eviction) calls :func:`collect`,
which thaws the whole heap and collects without freezing it again: what an exception or a
traceback still held at that moment is reclaimed by a later automatic collection, and the
next successful load freezes the heap again.
"""

import contextlib
import gc
import os
import threading
from collections.abc import Iterator

ENV = "SIE_GC_FREEZE"
_LOCK = threading.RLock()
_releases = 0


def enabled() -> bool:
    return os.environ.get(ENV) == "1"


def freeze() -> None:
    """After a successful load: collect, then exclude every surviving object from later collections.

    Skipped while a release runs on another thread, whose garbage may still be reachable.
    """
    if not enabled():
        return
    with _LOCK:
        if _releases:
            return
        gc.collect()
        gc.freeze()


def collect() -> int:
    """Thaw the heap and run a full collection; the heap stays thawed until the next load."""
    with _LOCK:
        if enabled():
            gc.unfreeze()
        return gc.collect()


@contextlib.contextmanager
def releasing() -> Iterator[None]:
    """Mark a model or adapter teardown in flight: thaw the heap, and let no load freeze it meanwhile.

    Thawing first lets an adapter whose ``unload()`` calls plain ``gc.collect()`` reclaim
    what the last freeze excluded.
    """
    global _releases
    with _LOCK:
        _releases += 1
        if enabled():
            gc.unfreeze()
    try:
        yield
    finally:
        with _LOCK:
            _releases -= 1
