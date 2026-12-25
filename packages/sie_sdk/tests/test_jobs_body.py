"""Pure jobs helpers: build_job_body slot mapping + result decoding (no transport)."""

from __future__ import annotations

import msgpack
import numpy as np
import pytest
from sie_sdk import build_job_body
from sie_sdk.jobs import decode_chunk_bytes, decode_result_item, job_chunks


def test_inline_list_source_becomes_items() -> None:
    body = build_job_body(source=["a", "b"], operation="encode", model="BAAI/bge-m3")
    assert body == {"operation": "encode", "model": "BAAI/bge-m3", "items": [{"text": "a"}, {"text": "b"}]}


def test_bare_string_source_is_one_text_item() -> None:
    body = build_job_body(source="embed me", operation="encode", model="m")
    assert body["items"] == [{"text": "embed me"}]
    assert "src" not in body


def test_return_sink_is_omitted() -> None:
    assert "sink" not in build_job_body(source=["a"], operation="encode", model="m", sink="return")
    assert "sink" not in build_job_body(source=["a"], operation="encode", model="m", sink=None)


@pytest.mark.parametrize(
    ("when", "expected"),
    [
        ("now", {}),
        (None, {}),
    ],
)
def test_when_trigger_mapping(when: str | None, expected: dict[str, str]) -> None:
    body = build_job_body(source=["a"], operation="encode", model="m", when=when)
    for key, value in expected.items():
        assert body[key] == value
    if not expected:
        assert "when" not in body


@pytest.mark.parametrize("when", ["schedule:*/5 * * * *", "*/5 * * * *", "watch:s3://in"])
def test_unavailable_when_trigger_is_rejected(when: str) -> None:
    with pytest.raises(ValueError, match="not available"):
        build_job_body(source=["a"], operation="encode", model="m", when=when)


def test_output_types_ride_only_when_set() -> None:
    assert build_job_body(source=["a"], operation="encode", model="m", output_types=["dense"])["output_types"] == [
        "dense"
    ]
    assert "output_types" not in build_job_body(source=["a"], operation="encode", model="m")


def test_options_forward_op_inputs_as_is() -> None:
    """Op inputs ride `options` (JOBS.md matrix): score query, extract labels/schema, generate sampling."""
    # score: options.query rides the wire untouched.
    score = build_job_body(
        source=["some text"],
        operation="score",
        model="BAAI/bge-m3",
        options={"query": "rank these documents"},
    )
    assert score["options"] == {"query": "rank these documents"}

    # extract: labels + output_schema forwarded as-is.
    extract = build_job_body(
        source=["some text"],
        operation="extract",
        model="urchade/gliner_small-v2.1",
        options={"labels": ["PERSON", "ORG"], "output_schema": {"type": "object"}},
    )
    assert extract["options"] == {"labels": ["PERSON", "ORG"], "output_schema": {"type": "object"}}

    # generate sampling forwarded as-is.
    generate = build_job_body(
        source=["some text"],
        operation="generate",
        model="Qwen/Qwen3-4B-Instruct-2507",
        options={"max_new_tokens": 64, "temperature": 0.0},
    )
    assert generate["options"] == {"max_new_tokens": 64, "temperature": 0.0}


def test_options_stay_off_the_wire_when_unset_or_empty() -> None:
    # Absent or empty options never ride (the shipped body stays byte-identical).
    assert "options" not in build_job_body(source=["a"], operation="encode", model="m")
    assert "options" not in build_job_body(source=["a"], operation="encode", model="m", options={})


def test_non_mapping_options_raises() -> None:
    with pytest.raises(ValueError, match="options must be a mapping"):
        build_job_body(source=["a"], operation="score", model="m", options=["query"])  # ty: ignore[invalid-argument-type]


def test_empty_inline_source_raises() -> None:
    with pytest.raises(ValueError, match="no items"):
        build_job_body(source=[], operation="encode", model="m")


@pytest.mark.parametrize("source", ["postgres://warehouse?query=x", "s3://bucket/in/", "upload://file-abc"])
def test_uri_source_raises(source: str) -> None:
    with pytest.raises(ValueError, match="source must be inline items"):
        build_job_body(source=source, operation="encode", model="m")


def test_listed_text_may_contain_a_uri() -> None:
    body = build_job_body(source=["see https://example.com"], operation="encode", model="m")
    assert body["items"] == [{"text": "see https://example.com"}]


@pytest.mark.parametrize("sink", ["garbage", "inplace", "postgres://wh?table=vecs", "upload://"])
def test_bad_sink_raises(sink: str) -> None:
    with pytest.raises(ValueError, match="sink must be"):
        build_job_body(source=["a"], operation="encode", model="m", sink=sink)


def _chunk_bytes(n: int, dims: int) -> bytes:
    items = [
        {
            "success": True,
            "id": str(i),
            "units": {"input_tokens": 5},
            "result_msgpack": msgpack.packb(
                {"dense": {"dims": dims, "values": [0.1 * j for j in range(dims)]}}, use_bin_type=True
            ),
        }
        for i in range(n)
    ]
    return msgpack.packb(items, use_bin_type=True)


def test_decode_result_item_yields_numpy_dense() -> None:
    raw = _chunk_bytes(n=1, dims=4)
    (item,) = msgpack.unpackb(raw, raw=False)
    decoded = decode_result_item(item)
    assert decoded["id"] == "0"
    assert decoded["success"] is True
    assert decoded["dims"] == 4
    assert isinstance(decoded["dense"], np.ndarray)
    assert decoded["dense"].shape == (4,)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param([{"item_id": "d1", "score": 0.9, "rank": 0}], id="score"),
        pytest.param({"entities": [{"text": "Ada", "label": "person", "score": 0.9}]}, id="extract"),
        pytest.param({"text": "Hello", "finish_reason": "stop"}, id="generate"),
    ],
)
def test_decode_result_item_returns_the_payload_of_every_operation(payload: object) -> None:
    decoded = decode_result_item(
        {"work_item_id": "0", "success": True, "result_msgpack": msgpack.packb(payload, use_bin_type=True)}
    )
    assert decoded["result"] == payload
    assert decoded["dense"] is None


def test_decode_result_item_returns_sparse_vectors() -> None:
    payload = {"sparse": {"indices": [3, 7], "values": [0.5, 0.25]}}
    decoded = decode_result_item(
        {"work_item_id": "0", "success": True, "result_msgpack": msgpack.packb(payload, use_bin_type=True)}
    )
    assert list(decoded["result"]["sparse"]["indices"]) == [3, 7]


def test_decode_result_item_has_no_result_for_a_failed_item() -> None:
    decoded = decode_result_item({"work_item_id": "0", "success": False, "error": "boom", "result_msgpack": None})
    assert decoded["result"] is None


def test_decode_chunk_bytes_all_items() -> None:
    decoded = decode_chunk_bytes(_chunk_bytes(n=3, dims=8))
    assert len(decoded) == 3
    assert all(d["dims"] == 8 for d in decoded)


def test_job_chunks_extracts_ref_metadata() -> None:
    """#2434: a settled chunk carries its charge under the unified name."""
    job = {
        "output": {
            "kind": "refs",
            "chunks": [
                {
                    "seq": 0,
                    "items": 3,
                    "state": "succeeded",
                    "ref": "payload-store/c0",
                    "units": 15,
                    "credits_charged": 15,
                    "rate_book_version": "book-v1",
                }
            ],
        }
    }
    chunks = job_chunks(job)
    assert chunks == [
        {
            "seq": 0,
            "items": 3,
            "state": "succeeded",
            "ref": "payload-store/c0",
            "units": 15,
            "credits_charged": 15,
            "credits_charged_decimal": None,
            "rate_book_version": "book-v1",
            "error": None,
        }
    ]


def test_job_chunks_leave_an_unsettled_chunk_uncharged() -> None:
    """A chunk the control plane has not acked yet reports no charge at all."""
    job = {
        "output": {
            "kind": "refs",
            "chunks": [{"seq": 1, "items": 3, "state": "spawned", "ref": None, "units": None}],
        }
    }
    (chunk,) = job_chunks(job)
    assert chunk["credits_charged"] is None
    assert chunk["credits_charged_decimal"] is None
    assert chunk["rate_book_version"] is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("15.140000", "15.140000"), ("0.000000", "0.000000"), (15.14, None), ("15.14", None), ("015.140000", None)],
)
def test_job_chunks_carry_a_well_formed_decimal_charge(raw: object, expected: str | None) -> None:
    job = {
        "output": {
            "chunks": [{"seq": 0, "credits_charged": 15, "credits_charged_decimal": raw, "rate_book_version": "v1"}],
        }
    }
    (chunk,) = job_chunks(job)
    assert chunk["credits_charged"] == 15
    assert chunk["credits_charged_decimal"] == expected
