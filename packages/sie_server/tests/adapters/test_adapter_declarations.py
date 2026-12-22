"""Adapters declare the question surfaces they answer, and every list of adapter classes agrees with them."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from sie_server.adapters import surfaces
from sie_server.api.systemone import DECISION_ADAPTERS, FIXED_QUESTION_ADAPTERS
from sie_server.config import routing

_ADAPTER_CLASSES = surfaces.adapter_classes()
_MANIFEST = Path(__file__).resolve().parents[2] / "bundles" / surfaces.MANIFEST_NAME


def _declaring(surface: str) -> set[str]:
    # An adapter without a spec declares no surface.
    return {
        f"{cls.__module__}:{cls.__name__}"
        for cls in _ADAPTER_CLASSES
        if surface in getattr(getattr(cls, "spec", None), "surfaces", ())
    }


@pytest.mark.parametrize(
    ("surface", "listed"),
    [
        ("decisions", DECISION_ADAPTERS),
        ("fixed_questions", FIXED_QUESTION_ADAPTERS),
        ("fixed_questions", routing._FIXED_QUESTION_ADAPTERS),
    ],
)
def test_a_list_names_exactly_the_adapters_that_declare_its_surface(surface: str, listed: frozenset[str]) -> None:
    for path in sorted(listed):
        module, name = path.split(":")
        adapter = getattr(importlib.import_module(module), name)
        assert surface in adapter.spec.surfaces, f"{path} is listed for {surface!r} but does not declare it"
    assert _declaring(surface) == set(listed)


def test_a_fixed_question_adapter_also_answers_decisions() -> None:
    assert _declaring("fixed_questions") <= _declaring("decisions")


def test_the_shipped_surfaces_manifest_is_generated_from_the_adapter_specs() -> None:
    assert _MANIFEST.read_text(encoding="utf-8") == surfaces.render(), "Regenerate it: mise run adapter-surfaces"


@pytest.mark.parametrize(
    ("module", "missing", "skipped"),
    [
        ("sie_server.adapters._kernels", "triton", True),
        ("sie_server.adapters._compat.child", "triton", True),
        ("sie_server.adapters.decider", "triton", False),
        ("sie_server.adapters._kernels", "einops", False),
    ],
)
def test_discovery_skips_only_a_private_module_missing_its_kernels(
    monkeypatch: pytest.MonkeyPatch, module: str, missing: str, skipped: bool
) -> None:
    def import_module(name: str) -> None:
        raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)

    monkeypatch.setattr(surfaces.pkgutil, "walk_packages", lambda *_args, **_kwargs: [SimpleNamespace(name=module)])
    monkeypatch.setattr(surfaces.importlib, "import_module", import_module)
    if skipped:
        assert surfaces.adapter_classes() == []
    else:
        with pytest.raises(ModuleNotFoundError):
            surfaces.adapter_classes()


@pytest.mark.parametrize("module", ["sie_server.adapters._kernels", "sie_server.adapters._compat.child"])
def test_a_class_declaring_surfaces_in_a_private_module_is_refused(
    monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    adapter = SimpleNamespace(__module__=module, __name__="Decider", spec=SimpleNamespace(surfaces=("decisions",)))
    monkeypatch.setattr(surfaces, "adapter_classes", lambda: [adapter])
    with pytest.raises(RuntimeError, match="public modules"):
        surfaces.render()
