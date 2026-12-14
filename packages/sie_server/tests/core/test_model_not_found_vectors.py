"""Replays conformance/model_not_found/echo_vectors.json on the single-instance server's not-found message."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sie_server.core.model_suggestions import model_not_found_message

VECTORS = Path(__file__).resolve().parents[4] / "conformance/model_not_found/echo_vectors.json"
CASES = json.loads(VECTORS.read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_the_requested_model_is_repeated_up_to_64_characters(case: dict[str, Any]) -> None:
    assert model_not_found_message(case["model"], ["BAAI/bge-m3"]) == f"Model '{case['shown']}' not found"

