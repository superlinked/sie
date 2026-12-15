"""The ``WorkResult`` TypedDict declares the result a worker publishes.

``packages/wire-fixtures/work_result.json`` pins that message. The worker
sidecar checks that it writes the fixture and the gateway that it reads it, so
a key the TypedDict and the fixture disagree on, other than the ones listed
here, fails here.
"""

from __future__ import annotations

import json
from pathlib import Path

from sie_sdk.queue_types import WorkResult

_FIXTURE = Path(__file__).parents[2] / "wire-fixtures" / "work_result.json"

# Keys the worker sidecar writes that the TypedDict does not declare.
_NOT_DECLARED = {"worker_direct"}

# Keys the TypedDict declares that no worker encoder in this repository writes.
# The gateway reads them as absent.
_NOT_WRITTEN = {"execution_identity_sha256"}


def _case(name: str) -> dict:
    return json.loads(_FIXTURE.read_text())[name]


def _declared() -> set[str]:
    return set(WorkResult.__required_keys__ | WorkResult.__optional_keys__)


def test_the_typed_dict_declares_every_key_of_a_full_work_result_but_the_listed_ones() -> None:
    full = set(_case("full"))
    assert full >= _NOT_DECLARED, "keys listed as not declared that the worker does not write"
    assert not _NOT_WRITTEN & full, "keys listed as not written that the worker writes"
    assert _declared() == (full - _NOT_DECLARED) | _NOT_WRITTEN


def test_a_minimal_work_result_carries_every_required_key() -> None:
    minimal = set(_case("minimal"))
    assert set(WorkResult.__required_keys__) <= minimal, "required keys missing from the minimal result"
    assert minimal - _NOT_DECLARED <= _declared(), "keys of the minimal result the TypedDict does not declare"
