"""The ``WorkItem`` TypedDict declares the work item the gateway publishes.

``packages/wire-fixtures/work_item.json`` pins that message. The gateway checks
that it writes the fixture and the worker sidecar that it reads it, so a key
the TypedDict and the fixture disagree on fails here.
"""

from __future__ import annotations

import json
from pathlib import Path

from sie_sdk.queue_types import WorkItem

_FIXTURE = Path(__file__).parents[2] / "wire-fixtures" / "work_item.json"


def _case(name: str) -> dict:
    return json.loads(_FIXTURE.read_text())[name]


def _declared() -> set[str]:
    return set(WorkItem.__required_keys__ | WorkItem.__optional_keys__)


def test_the_typed_dict_declares_every_key_of_a_full_work_item() -> None:
    assert _declared() == set(_case("full"))


def test_a_minimal_work_item_carries_every_required_key_and_only_declared_keys() -> None:
    minimal = set(_case("minimal"))
    assert set(WorkItem.__required_keys__) <= minimal, "required keys missing from the minimal item"
    assert minimal <= _declared(), "keys of the minimal item the TypedDict does not declare"
