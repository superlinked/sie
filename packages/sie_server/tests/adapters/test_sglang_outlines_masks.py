"""The SGLang child reuses each Outlines state's mask, and every reused mask equals the engine's own."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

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

    module = ModuleType("outlines_backend")
    module.OutlinesGrammar = OutlinesGrammar  # type: ignore[attr-defined]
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
