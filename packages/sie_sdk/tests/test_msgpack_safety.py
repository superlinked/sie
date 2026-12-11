from __future__ import annotations

from unittest.mock import patch

import msgpack
import numpy as np
import pytest
from sie_sdk import SIEAsyncClient, SIEClient
from sie_sdk import _msgpack as _msgpack_module
from sie_sdk._msgpack import UnsafeMessagePackError, packb, unpackb
from sie_sdk.jobs import decode_chunk_bytes


def _object_array_sentinel() -> dict[bytes, object]:
    return {
        b"nd": True,
        b"type": "|O",
        b"kind": b"O",
        b"shape": [1],
        b"data": b"attacker-controlled-pickle",
    }


@pytest.mark.parametrize(
    "array",
    [
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([1, 2], dtype=np.int32),
        np.array([[1.0, 2.0]], dtype=np.float16),
        np.array([[1.0, 2.0]], dtype=np.float32),
        np.array([1, 2], dtype=np.uint8),
        np.array([1, 2], dtype=np.uint16),
    ],
)
def test_numeric_msgpack_round_trip_preserves_array(array: np.ndarray) -> None:
    decoded = unpackb(packb({"value": array}), numeric_arrays=True)["value"]

    assert isinstance(decoded, np.ndarray)
    assert decoded.dtype == array.dtype
    assert decoded.shape == array.shape
    np.testing.assert_array_equal(decoded, array)


@pytest.mark.parametrize(
    "array",
    [
        np.array([object()], dtype=object),
        np.array([(1,)], dtype=[("value", "<i4")]),
    ],
)
def test_numeric_msgpack_encoder_rejects_object_and_structured_arrays(array: np.ndarray) -> None:
    with pytest.raises(UnsafeMessagePackError):
        packb({"value": array})


def test_packb_reused_packer_stays_correct_after_a_failed_pack() -> None:
    # #1137: packb reuses one packer per thread. A pack that raises in the
    # NumPy default hook must not poison the reused packer for later calls.
    with pytest.raises(UnsafeMessagePackError):
        packb({"value": np.array([object()], dtype=object)})

    array = np.array([1.0, 2.0], dtype=np.float32)
    first = packb({"value": array})
    assert first == packb({"value": array})
    decoded = unpackb(first, numeric_arrays=True)["value"]
    assert isinstance(decoded, np.ndarray)
    np.testing.assert_array_equal(decoded, array)
    assert packb({"a": 1}) == msgpack.packb({"a": 1}, use_bin_type=True)


def test_packb_from_multiple_threads_matches_fresh_packs() -> None:
    # #1137: the reused packers are per-thread, so concurrent packb calls
    # must not interleave partial buffers.
    from concurrent.futures import ThreadPoolExecutor

    def pack_one(index: int) -> bytes:
        return packb({"i": index, "v": np.array([index], dtype=np.int32)})

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(pack_one, range(64)))

    for index, raw in enumerate(results):
        decoded = unpackb(raw, numeric_arrays=True)
        assert decoded["i"] == index
        np.testing.assert_array_equal(decoded["v"], np.array([index], dtype=np.int32))


def test_packb_evicts_packer_after_an_oversized_result() -> None:
    # #1199 review: the reused native packer retains its buffer capacity
    # after a large pack; evicting it after oversized results bounds the
    # scratch memory a long-lived thread pins.
    large = packb({"blob": b"x" * (_msgpack_module._PACKER_EVICT_BYTES + 16)})
    assert len(large) > _msgpack_module._PACKER_EVICT_BYTES
    assert True not in getattr(_msgpack_module._packers_local, "packers", {})

    # Small packs still work (and repopulate the thread cache).
    assert packb({"a": 1}) == msgpack.packb({"a": 1}, use_bin_type=True)
    assert True in _msgpack_module._packers_local.packers


def test_packb_evicts_packer_on_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    # A Ctrl+C mid-pack skips ``except Exception``; eviction must cover
    # BaseException too or the oversized buffer survives into later packs.
    class ExplodingPacker:
        def pack(self, value: object) -> bytes:
            raise KeyboardInterrupt

    monkeypatch.setattr(_msgpack_module, "_thread_packer", lambda use_bin_type: ExplodingPacker())
    _msgpack_module._packers_local.packers = {True: ExplodingPacker()}

    with pytest.raises(KeyboardInterrupt):
        packb({"a": 1})
    assert True not in _msgpack_module._packers_local.packers


@pytest.mark.parametrize(
    "sentinel",
    [
        _object_array_sentinel(),
        {b"nd": True, b"type": "<i4", b"kind": b"V", b"shape": [1], b"data": b"\0\0\0\0"},
        {b"nd": True, b"type": "<f4", b"shape": [2], b"data": b"\0\0\0\0"},
        {b"nd": True, b"type": "<f4", b"shape": [True], b"data": b"\0\0\0\0"},
    ],
)
def test_numeric_msgpack_decoder_rejects_unsafe_or_malformed_arrays(
    sentinel: dict[bytes, object],
) -> None:
    raw = packb({"value": sentinel})

    with patch("msgpack_numpy.pickle.loads") as pickle_loads:
        with pytest.raises(UnsafeMessagePackError):
            unpackb(raw, numeric_arrays=True)

    pickle_loads.assert_not_called()


def test_job_chunk_decoders_never_unpickle_outer_or_inner_payloads() -> None:
    inner = packb({"dense": {"dims": 1, "values": _object_array_sentinel()}})
    outer = packb(
        [
            {"id": "inner", "success": True, "result_msgpack": inner},
            _object_array_sentinel(),
        ]
    )

    with patch("msgpack_numpy.pickle.loads") as pickle_loads:
        decoded = decode_chunk_bytes(outer)

    pickle_loads.assert_not_called()
    assert len(decoded) == 2
    assert decoded[0]["id"] == "inner"
    assert decoded[0]["dense"] is None


@pytest.mark.asyncio
async def test_client_construction_does_not_patch_process_global_msgpack() -> None:
    before = (msgpack.Packer, msgpack.Unpacker, msgpack.packb, msgpack.unpackb)

    sync_client = SIEClient("https://gateway.example.test")
    async_client = SIEAsyncClient("https://gateway.example.test")
    sync_client.close()
    await async_client.close()

    assert (msgpack.Packer, msgpack.Unpacker, msgpack.packb, msgpack.unpackb) == before
