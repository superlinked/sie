"""The ``WorkResult`` TypedDict declares the result a worker publishes.

``packages/wire-fixtures/work_result.json`` pins that message. The worker
sidecar checks that it writes the fixture and the gateway that it reads it, so
a key or value type the TypedDict and the fixture disagree on, other than the
keys listed here, fails here.
"""

from __future__ import annotations

import json
import types
import typing
from pathlib import Path

import pytest
from sie_sdk.queue_types import UnitCounts, WorkResult

_FIXTURE = Path(__file__).parents[2] / "wire-fixtures" / "work_result.json"

# Keys the TypedDict declares that no worker encoder in this repository writes.
# The gateway reads them as absent.
_NOT_WRITTEN = {"execution_identity_sha256"}


def _case(name: str) -> dict:
    return json.loads(_FIXTURE.read_text())[name]


def _declared() -> set[str]:
    return set(WorkResult.__required_keys__ | WorkResult.__optional_keys__)


def _accepts(hint: object, value: object) -> bool:
    """Whether ``value``, as the fixture writes it in JSON, has type ``hint``.

    The fixture writes a msgpack bin as the list of its bytes.
    """
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        return any(_accepts(arm, value) for arm in typing.get_args(hint))
    if hint is type(None):
        return value is None
    if hint is bytes:
        return isinstance(value, list) and all(isinstance(byte, int) and 0 <= byte < 256 for byte in value)
    if hint is bool:
        return isinstance(value, bool)
    if hint is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if hint is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if hint is str:
        return isinstance(value, str)
    if typing.is_typeddict(hint):
        fields = typing.get_type_hints(hint)
        return isinstance(value, dict) and all(
            key in fields and _accepts(fields[key], item) for key, item in value.items()
        )
    raise AssertionError(f"no fixture check for {hint!r}")


def test_the_typed_dict_declares_every_key_of_a_full_work_result() -> None:
    full = set(_case("full"))
    assert not _NOT_WRITTEN & full, "keys listed as not written that the worker writes"
    assert _declared() == full | _NOT_WRITTEN


def test_a_minimal_work_result_carries_every_required_key() -> None:
    minimal = set(_case("minimal"))
    assert set(WorkResult.__required_keys__) <= minimal, "required keys missing from the minimal result"
    assert minimal <= _declared(), "keys of the minimal result the TypedDict does not declare"


@pytest.mark.parametrize("case", ["full", "minimal"])
def test_every_value_of_a_work_result_has_its_declared_type(case: str) -> None:
    fields = typing.get_type_hints(WorkResult)
    wrong = {key: value for key, value in _case(case).items() if not _accepts(fields[key], value)}
    assert not wrong, f"values whose type the TypedDict does not declare: {wrong}"


def test_unit_counts_declares_every_unit_the_worker_writes() -> None:
    units = _case("full")["units"]
    assert set(UnitCounts.__optional_keys__) == set(units)
    assert not UnitCounts.__required_keys__
    # The worker writes an unset count as nil.
    assert all(_accepts(hint, None) for hint in typing.get_type_hints(UnitCounts).values())
