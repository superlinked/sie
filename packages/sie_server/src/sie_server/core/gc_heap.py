"""Keep the long-lived heap of a serving process out of the cyclic garbage collector.

A loaded server holds hundreds of thousands of long-lived objects (framework modules,
tokenizers, model state). Every full collection walks all of them; under request load that
is a pause of 100 ms or more every few seconds, while the objects a request creates are
freed by reference counting. ``sie-server serve`` therefore freezes the heap after each
model load and warm-up (``SIE_GC_FREEZE=0`` turns this off). Code that must release cyclic
garbage, such as an unload or OOM recovery, calls :func:`collect`, which thaws the heap
first so that frozen objects which have become garbage are reclaimed as well.
"""

import gc
import os

ENV = "SIE_GC_FREEZE"


def enabled() -> bool:
    return os.environ.get(ENV) == "1"


def freeze() -> None:
    """Collect, then exclude every surviving object from later collections (serving only)."""
    if not enabled():
        return
    gc.collect()
    gc.freeze()


def collect() -> int:
    """``gc.collect()`` over the whole heap, frozen objects included; survivors are refrozen."""
    if not enabled() or gc.get_freeze_count() == 0:
        return gc.collect()
    gc.unfreeze()
    try:
        return gc.collect()
    finally:
        gc.freeze()
