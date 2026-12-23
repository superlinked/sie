"""The SGLang child reuses Outlines masks and grammar builds without changing what a request gets."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

_COMPAT_DIR = Path(__file__).parents[2] / "src/sie_server/adapters/sglang/_compat"
_VOCAB = 16


class _Guide:
    def __init__(self, allowed: dict[int, list[int]]) -> None:
        self.allowed = allowed
        self.reads = 0

    def get_next_instruction(self, state: int) -> SimpleNamespace:
        self.reads += 1
        return SimpleNamespace(tokens=self.allowed[state])


def _engine_module() -> ModuleType:
    """An ``OutlinesGrammar`` with the ``fill_vocab_mask`` of SGLang 0.5.10 and 1.0.0."""

    class OutlinesGrammar:
        def __init__(self, guide: _Guide, state: int = 0) -> None:
            self.guide = guide
            self.state = state

        def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
            tokens = torch.tensor(self.guide.get_next_instruction(self.state).tokens, dtype=torch.int64)
            row = vocab_mask[idx]
            row.fill_(1)
            row.scatter_(0, tokens, torch.zeros_like(tokens, dtype=torch.bool))

        def copy(self) -> OutlinesGrammar:
            return OutlinesGrammar(self.guide)

        def maybe_init_reasoning(self, reasoning: bool) -> None:
            self.reasoning = reasoning

    class BaseGrammarBackend:
        def __init__(self) -> None:
            self.executor = ThreadPoolExecutor()
            self.cache: dict[tuple[str, str], OutlinesGrammar] = {}
            self.release = threading.Event()
            self.builds = 0

        def _init_value_dispatch(self, key: tuple[str, str], require_reasoning: bool) -> OutlinesGrammar:
            self.builds += 1
            assert self.release.wait(5)
            if key[1] == "broken":
                raise ValueError(key[1])
            return OutlinesGrammar(_Guide({0: [1]}))

        def get_cached_or_future_value(self, key: tuple[str, str], require_reasoning: bool) -> tuple[object, bool]:
            value = self.cache.get(key)
            if value:
                copied = value.copy()
                copied.maybe_init_reasoning(require_reasoning)
                return copied, True
            return self.executor.submit(self._init_value_dispatch, key, require_reasoning), False

        def set_cache(self, key: tuple[str, str], value: Any) -> None:
            self.cache[key] = value

    class InvalidGrammarObject:
        def __init__(self, error_message: str) -> None:
            self.error_message = error_message

        def copy(self) -> InvalidGrammarObject:
            return self

        def maybe_init_reasoning(self, reasoning: bool) -> None:
            pass

    module = ModuleType("outlines_backend")
    module.OutlinesGrammar = OutlinesGrammar  # type: ignore[attr-defined]
    module.BaseGrammarBackend = BaseGrammarBackend  # type: ignore[attr-defined]
    module.InvalidGrammarObject = InvalidGrammarObject  # type: ignore[attr-defined]
    return module


@pytest.fixture
def compat() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sie_outlines_masks", _COMPAT_DIR / "sie_outlines_masks.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mask(grammar: object, rows: int = 2, idx: int = 1) -> torch.Tensor:
    mask = torch.zeros(rows, _VOCAB, dtype=torch.bool)
    grammar.fill_vocab_mask(mask, idx)  # type: ignore[attr-defined]
    return mask


def test_a_reused_mask_equals_the_engines_and_is_built_once(compat: ModuleType) -> None:
    allowed = {0: [1, 2], 1: list(range(_VOCAB)), 2: [_VOCAB - 1]}
    plain, patched = _engine_module(), _engine_module()
    compat._patch_outlines_module(patched)
    guide = _Guide(allowed)
    for _ in range(3):
        for state in allowed:
            expected = _mask(plain.OutlinesGrammar(_Guide(allowed), state))
            assert torch.equal(_mask(patched.OutlinesGrammar(guide, state)), expected)
    assert guide.reads == len(allowed)


def test_a_filled_row_can_change_without_changing_the_kept_mask(compat: ModuleType) -> None:
    module = _engine_module()
    compat._patch_outlines_module(module)
    grammar = module.OutlinesGrammar(_Guide({0: [3]}))
    first = _mask(grammar)
    kept = first.clone()
    first.fill_(0)
    assert torch.equal(_mask(grammar), kept)


def test_guides_do_not_share_masks(compat: ModuleType) -> None:
    module = _engine_module()
    compat._patch_outlines_module(module)
    one, other = (_mask(module.OutlinesGrammar(_Guide({0: [token]}))) for token in (1, 2))
    assert not torch.equal(one, other)


def test_the_least_recently_used_mask_is_dropped_at_the_limit(
    compat: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compat, "MAX_MASK_BYTES", 2 * _VOCAB)
    module = _engine_module()
    compat._patch_outlines_module(module)
    guide = _Guide({0: [0], 1: [1], 2: [2]})
    for state in (0, 1, 0, 2):
        _mask(module.OutlinesGrammar(guide, state))
    assert guide.reads == 3
    _mask(module.OutlinesGrammar(guide, 0))
    assert guide.reads == 3
    _mask(module.OutlinesGrammar(guide, 1))
    assert guide.reads == 4


def _backend(compat: ModuleType) -> Any:
    module = _engine_module()
    compat._patch_outlines_module(module)
    backend = module.BaseGrammarBackend()
    backend.invalid = module.InvalidGrammarObject
    return backend


def test_requests_that_wait_for_one_schema_share_its_build(compat: ModuleType) -> None:
    backend = _backend(compat)
    key = ("json", "{}")
    answers = [backend.get_cached_or_future_value(key, reasoning) for reasoning in (False, True, False)]
    assert [hit for _, hit in answers] == [False, False, False]
    backend.release.set()
    grammars = [future.result(5) for future, _ in answers]
    assert backend.builds == 1
    assert len({id(grammar) for grammar in grammars}) == 3
    assert len({id(grammar.guide) for grammar in grammars}) == 1
    assert [grammar.reasoning for grammar in grammars] == [False, True, False]

    backend.cache[key] = grammars[0].copy()
    cached, hit = backend.get_cached_or_future_value(key, True)
    assert hit
    assert cached.guide is grammars[0].guide
    assert backend.builds == 1


def test_different_schemas_are_built_separately(compat: ModuleType) -> None:
    backend = _backend(compat)
    backend.release.set()
    futures = [backend.get_cached_or_future_value(("json", schema), False)[0] for schema in ("a", "b")]
    one, other = (future.result(5) for future in futures)
    assert backend.builds == 2
    assert one.guide is not other.guide


def test_a_cancelled_request_does_not_cancel_the_build_of_another(compat: ModuleType) -> None:
    backend = _backend(compat)
    first, second = (backend.get_cached_or_future_value(("json", "{}"), False)[0] for _ in range(2))
    assert first.cancel()
    backend.release.set()
    assert second.result(5).guide is not None
    assert backend.builds == 1


def test_a_failed_build_reaches_every_request_and_can_be_tried_again(compat: ModuleType) -> None:
    backend = _backend(compat)
    futures: list[Future[object]] = [backend.get_cached_or_future_value(("json", "broken"), False)[0] for _ in range(2)]
    backend.release.set()
    for future in futures:
        with pytest.raises(ValueError, match="broken"):
            future.result(5)
    backend.executor.shutdown(wait=True)
    backend.executor = ThreadPoolExecutor()
    again, _ = backend.get_cached_or_future_value(("json", "broken"), False)
    with pytest.raises(ValueError, match="broken"):
        again.result(5)
    assert backend.builds == 2


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


def _time_out(backend: Any, compat: ModuleType, key: tuple[str, str]) -> None:
    """Give up on a request as SGLang's grammar manager does."""
    waiting, hit = backend.get_cached_or_future_value(key, False)
    assert not hit
    waiting.cancel()
    backend.set_cache(key, backend.invalid(compat.BUILD_TIMED_OUT))


def test_a_build_that_outlives_the_engines_wait_serves_a_later_request(compat: ModuleType) -> None:
    backend = _backend(compat)
    key = ("json", "{}")
    _time_out(backend, compat, key)
    joined, hit = backend.get_cached_or_future_value(key, False)
    assert not hit
    backend.release.set()
    guide = joined.result(5).guide
    backend.executor.shutdown(wait=True)

    grammar, hit = backend.get_cached_or_future_value(key, True)
    assert hit
    assert grammar.guide is guide
    assert grammar.reasoning
    assert backend.builds == 1


def test_a_build_over_the_limit_is_refused_and_tried_again_later(
    compat: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock()
    monkeypatch.setattr(compat, "time", clock)
    backend = _backend(compat)
    key = ("json", "{}")
    _time_out(backend, compat, key)

    clock.now = compat.MAX_BUILD_S + 1
    while_it_runs, hit = backend.get_cached_or_future_value(key, False)
    assert hit
    assert while_it_runs.error_message == compat.BUILD_TOO_LONG

    backend.release.set()
    backend.executor.shutdown(wait=True)
    after_it, hit = backend.get_cached_or_future_value(key, False)
    assert hit
    assert after_it.error_message == compat.BUILD_TOO_LONG
    assert backend.builds == 1

    clock.now += compat.REFUSAL_S
    backend.executor = ThreadPoolExecutor()
    again, hit = backend.get_cached_or_future_value(key, False)
    assert not hit
    assert again.result(5).guide is not None
    assert backend.builds == 2


def test_an_invalid_schema_stays_refused(compat: ModuleType) -> None:
    backend = _backend(compat)
    backend.set_cache(("json", "{}"), backend.invalid("not a schema"))
    refused, hit = backend.get_cached_or_future_value(("json", "{}"), False)
    assert hit
    assert refused.error_message == "not a schema"
    assert backend.builds == 0


def test_an_engine_without_the_grammar_class_is_refused(compat: ModuleType) -> None:
    with pytest.raises(RuntimeError, match="does not expose OutlinesGrammar"):
        compat._patch_outlines_module(ModuleType("outlines_backend"))


@pytest.mark.parametrize("enabled", [True, False])
def test_child_sitecustomize_installs_the_hook(tmp_path: Path, enabled: bool) -> None:
    package = tmp_path / "sglang/srt/constrained"
    package.mkdir(parents=True)
    for directory in (tmp_path / "sglang", tmp_path / "sglang/srt", package):
        (directory / "__init__.py").write_text("")
    (package / "outlines_backend.py").write_text(
        "class OutlinesGrammar:\n    def fill_vocab_mask(self, vocab_mask, idx):\n        pass\n"
        "class BaseGrammarBackend:\n    def get_cached_or_future_value(self, key, require_reasoning):\n        pass\n"
        "    def set_cache(self, key, value):\n        pass\n"
        "class InvalidGrammarObject:\n    pass\n"
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("SIE_SGLANG_")}
    env["PYTHONPATH"] = os.pathsep.join((str(_COMPAT_DIR), str(tmp_path)))
    if enabled:
        env["SIE_SGLANG_OUTLINES_MASK_REUSE"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sglang.srt.constrained.outlines_backend import OutlinesGrammar as G; "
            "print(getattr(G, '_sie_outlines_mask_reuse', False))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == str(enabled)
    assert "Error in sitecustomize" not in result.stderr
