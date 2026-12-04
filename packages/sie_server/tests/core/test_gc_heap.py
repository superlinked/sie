import gc
import weakref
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


def test_off_unless_enabled(monkeypatch):
    monkeypatch.delenv(gc_heap.ENV, raising=False)
    freeze = Mock()
    monkeypatch.setattr(gc, "freeze", freeze)
    gc_heap.freeze()
    gc_heap.collect()
    freeze.assert_not_called()


def test_freeze_excludes_the_heap_and_collect_still_releases_frozen_cycles(monkeypatch):
    monkeypatch.setenv(gc_heap.ENV, "1")
    node = Node()
    gone = weakref.ref(node)
    gc_heap.freeze()
    assert gc.get_freeze_count() > 0
    del node
    gc.collect()
    assert gone() is not None, "a plain collection skips frozen objects"
    gc_heap.collect()
    assert gone() is None
    assert gc.get_freeze_count() > 0, "survivors are frozen again"


def test_collect_without_a_frozen_heap_is_a_plain_collection(monkeypatch):
    monkeypatch.setenv(gc_heap.ENV, "1")
    gc.unfreeze()
    freeze = Mock()
    monkeypatch.setattr(gc, "freeze", freeze)
    node = Node()
    gone = weakref.ref(node)
    del node
    gc_heap.collect()
    assert gone() is None
    freeze.assert_not_called()


def test_a_load_freezes_the_heap_when_serving(monkeypatch):
    monkeypatch.setenv(gc_heap.ENV, "1")
    gc.unfreeze()
    model_loader._run_load_with_markers("m", "cpu", Mock())
    assert gc.get_freeze_count() > 0


def test_freeze_and_collect_hold_one_lock(monkeypatch):
    monkeypatch.setenv(gc_heap.ENV, "1")
    seen = []
    monkeypatch.setattr(gc, "collect", lambda *args: seen.append(gc_heap._LOCK._is_owned()) or 0)
    gc_heap.freeze()
    gc_heap.collect()
    assert seen
    assert all(seen)


def test_a_failed_release_collects_once_its_exception_is_gone(monkeypatch):
    calls = []
    monkeypatch.setattr(gc_heap, "collect", lambda: calls.append("collect") or 0)
    adapter = Mock()
    adapter.unload.side_effect = lambda: calls.append("unload") or (_ for _ in ()).throw(RuntimeError("unload"))
    assert registry.ModelRegistry._release_failed_load_sync(Mock(), adapter, "m") is False
    assert calls == ["collect", "unload", "collect"]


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
