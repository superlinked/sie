import gc
import re
import weakref
from pathlib import Path
from unittest.mock import Mock

import pytest
from sie_server.core import gc_heap, model_loader, registry


class Node:
    def __init__(self) -> None:
        self.peer = self


@pytest.fixture(autouse=True)
def refrozen():
    # The suite's conftest freezes the heap once; leave it frozen after each test.
    yield
    gc.freeze()


@pytest.fixture
def freezes(monkeypatch):
    """Serving mode, with every gc.freeze() call recorded instead of made."""
    monkeypatch.setenv(gc_heap.ENV, "1")
    calls = Mock()
    monkeypatch.setattr(gc, "freeze", calls)
    return calls


def test_off_unless_enabled(monkeypatch):
    monkeypatch.delenv(gc_heap.ENV, raising=False)
    freeze = Mock()
    monkeypatch.setattr(gc, "freeze", freeze)
    gc_heap.freeze()
    gc_heap.collect()
    freeze.assert_not_called()


def test_collect_reclaims_frozen_cycles_and_leaves_the_heap_thawed(monkeypatch):
    monkeypatch.setenv(gc_heap.ENV, "1")
    node = Node()
    gone = weakref.ref(node)
    gc_heap.freeze()
    assert gc.get_freeze_count() > 0
    del node
    gc.collect()
    assert gone() is not None, "a plain collection skips frozen objects"
    freeze = Mock()
    monkeypatch.setattr(gc, "freeze", freeze)
    gc_heap.collect()
    assert gone() is None
    freeze.assert_not_called()


def test_a_load_freezes_the_heap_when_serving(freezes):
    model_loader._run_load_with_markers("m", "cpu", Mock())
    freezes.assert_called_once()


def test_no_freeze_while_a_release_is_in_flight(freezes):
    with gc_heap.releasing():
        gc_heap.freeze()
    freezes.assert_not_called()
    gc_heap.freeze()
    freezes.assert_called_once()


def test_freeze_and_collect_hold_one_lock(monkeypatch):
    monkeypatch.setenv(gc_heap.ENV, "1")
    seen = []
    monkeypatch.setattr(gc, "collect", lambda *args: seen.append(gc_heap._LOCK._is_owned()) or 0)
    monkeypatch.setattr(gc, "freeze", Mock())
    gc_heap.freeze()
    gc_heap.collect()
    assert seen
    assert all(seen)


@pytest.mark.parametrize("unload_raises", [False, True])
def test_a_failed_load_release_never_freezes(freezes, unload_raises):
    adapter = Mock()

    def unload():
        gc_heap.freeze()  # a load on another thread finishing mid-release
        if unload_raises:
            raise RuntimeError("unload")

    adapter.unload.side_effect = unload
    released = registry.ModelRegistry._release_failed_load_sync(Mock(), adapter, "m")
    assert released is not unload_raises
    freezes.assert_not_called()


def test_an_unload_teardown_never_freezes(freezes):
    registry._released(gc_heap.freeze)
    freezes.assert_not_called()


def test_a_failed_load_error_no_longer_holds_its_allocations_at_release():
    def load():
        allocation = Node()
        held.append(weakref.ref(allocation))
        raise RuntimeError("CUDA out of memory")

    held: list[weakref.ref] = []
    try:
        load()
    except RuntimeError as error:
        failure = error
    alive_at_release = []
    with pytest.raises(RuntimeError, match="out of memory"):
        registry._raise_after_release(
            failure, lambda: alive_at_release.append(gc.collect() >= 0 and held[0]() is not None)
        )
    assert alive_at_release == [False]


def test_every_release_collects_through_gc_heap():
    """LoRA eviction, OCR and pruner unloads, OOM recovery: each thaws the heap via gc_heap.collect()."""
    root = Path(gc_heap.__file__).parents[1]
    plain = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if path.name != "gc_heap.py" and re.search(r"^\s*gc\.collect\(\)", path.read_text(), re.MULTILINE)
    ]
    assert plain == []


def test_a_release_thaws_the_heap_for_an_adapter_that_collects_on_its_own(monkeypatch):
    monkeypatch.setenv(gc_heap.ENV, "1")
    node = Node()
    gone = weakref.ref(node)
    gc_heap.freeze()
    del node
    freeze = Mock()
    monkeypatch.setattr(gc, "freeze", freeze)
    registry._released(gc.collect)  # an out-of-tree unload() that calls plain gc.collect()
    assert gone() is None
    freeze.assert_not_called()
