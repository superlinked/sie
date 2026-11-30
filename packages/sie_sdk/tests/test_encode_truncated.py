from __future__ import annotations

import numpy as np
from sie_sdk.client._shared import parse_encode_results


def test_parse_encode_results_keeps_only_a_true_truncated_flag() -> None:
    dense = {"values": np.zeros(2, dtype=np.float32)}
    fits, cut, explicit_false = parse_encode_results(
        [
            {"id": "fits", "dense": dense},
            {"id": "cut", "dense": dense, "truncated": True},
            {"id": "false", "dense": dense, "truncated": False},
        ]
    )
    assert "truncated" not in fits
    assert cut["truncated"] is True
    assert "truncated" not in explicit_false
