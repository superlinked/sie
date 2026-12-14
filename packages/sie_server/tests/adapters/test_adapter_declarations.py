"""Adapters declare the question surfaces they answer, and every list of adapter classes agrees with them."""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import pytest
import sie_server.adapters as adapters_pkg
from sie_server.adapters.base import ModelAdapter
from sie_server.api.systemone import DECISION_ADAPTERS, FIXED_QUESTION_ADAPTERS
from sie_server.config import routing

# Optional dependencies an adapter module may import at module level. A module that fails to
# import for any other reason fails the test, since its declarations would go unchecked.
_OPTIONAL_DEPENDENCIES = frozenset({"triton"})


def _adapter_classes() -> list[type[ModelAdapter]]:
    classes: list[type[ModelAdapter]] = []
    for info in pkgutil.walk_packages(adapters_pkg.__path__, prefix=f"{adapters_pkg.__name__}."):
        try:
            module = importlib.import_module(info.name)
        except ModuleNotFoundError as error:
            if (error.name or "").split(".")[0] in _OPTIONAL_DEPENDENCIES:
                continue
            raise
        classes.extend(
            obj
            for _, obj in inspect.getmembers(module, inspect.isclass)
            if obj.__module__ == info.name and issubclass(obj, ModelAdapter) and not inspect.isabstract(obj)
        )
    return classes


_ADAPTER_CLASSES = _adapter_classes()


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
