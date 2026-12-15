"""The engine sends ``units`` to its sidecar as ``work_result.json`` pins them.

The sidecar copies the engine's ``UnitCounts`` onto the result it publishes, and
checks that result against ``packages/wire-fixtures/work_result.json``. Here
the engine's side is checked: the same fields, in the same order, encoded by
the IPC response encoder as a map with named keys, never as a positional array.
"""

from __future__ import annotations

import json
from pathlib import Path

import msgpack
from sie_server.ipc_server import _encode_envelope
from sie_server.ipc_types import BatchOutcome, ItemOutcome, ResponseEnvelope, UnitCounts

_FIXTURE = Path(__file__).parents[2] / "wire-fixtures" / "work_result.json"


def _units() -> dict[str, int]:
    return json.loads(_FIXTURE.read_text())["full"]["units"]


def test_the_engine_declares_the_units_of_the_fixture_in_order() -> None:
    assert UnitCounts.__struct_fields__ == tuple(_units())


def test_the_engine_encodes_units_as_a_named_map() -> None:
    units = _units()
    outcome = ItemOutcome(
        work_item_id="req-1.0",
        request_id="req-1",
        item_index=0,
        disposition="publish_and_ack",
        units=UnitCounts(**units),
    )
    frame = _encode_envelope(
        ResponseEnvelope(version=1, request_id="ipc-1", ok=True, body=BatchOutcome(outcomes=[outcome]))
    )
    sent = msgpack.unpackb(frame, raw=False)["body"]["outcomes"][0]["units"]
    assert isinstance(sent, dict), "units are a map, not a positional array"
    assert list(sent) == list(units)
    assert sent == units
