"""Graph recordings stay apart from GPU random draws on other threads."""

from __future__ import annotations

import threading
from unittest.mock import Mock

import pytest
import torch
from sie_server.adapters._cuda_graphs import RECORDING_LOCK, recordings_held_off
from sie_server.core.model_loader import _run_load_with_markers


def _adapter(**attributes) -> tuple[Mock, dict[str, bool]]:
    held: dict[str, bool] = {}
    adapter = Mock(**{"manages_own_load_timeout": False, **attributes})
    adapter.load.side_effect = lambda device: held.update(load=RECORDING_LOCK.locked())
    adapter.warmup.side_effect = lambda: held.update(warmup=RECORDING_LOCK.locked())
    return adapter, held


def test_no_runner_records_while_a_block_holds_recordings_off():
    with pytest.raises(RuntimeError, match="draw"), recordings_held_off():
        assert not RECORDING_LOCK.acquire(blocking=False)
        raise RuntimeError("draw")
    assert not RECORDING_LOCK.locked()


def test_blocks_overlap_and_the_last_one_lets_recordings_resume():
    entered, leave = threading.Event(), threading.Event()

    def hold():
        with recordings_held_off():
            entered.set()
            leave.wait(10)

    other = threading.Thread(target=hold)
    with recordings_held_off():
        other.start()
        assert entered.wait(10), "a second block must not wait for the first"
    assert RECORDING_LOCK.locked()
    leave.set()
    other.join(10)
    assert not RECORDING_LOCK.locked()


def test_a_block_waits_for_the_recording_in_progress():
    entered = threading.Event()

    def hold():
        with recordings_held_off():
            entered.set()

    other = threading.Thread(target=hold)
    with RECORDING_LOCK:
        other.start()
        assert not entered.wait(0.1)
    assert entered.wait(10)
    other.join(10)


def test_a_load_holds_recordings_off_and_its_warm_up_can_record():
    adapter, held = _adapter()
    _run_load_with_markers("m", "cuda:0", adapter)
    assert held == {"load": True, "warmup": False}


def test_a_failed_load_lets_recordings_resume():
    adapter, _ = _adapter()
    adapter.load.side_effect = RuntimeError("load")
    with pytest.raises(RuntimeError, match="load"):
        _run_load_with_markers("m", "cuda:0", adapter)
    assert not RECORDING_LOCK.locked()


def test_an_engine_starting_in_its_own_process_does_not_hold_recordings_off():
    adapter, held = _adapter(manages_own_load_timeout=True)
    _run_load_with_markers("m", "cuda:0", adapter)
    assert held == {"load": False, "warmup": False}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_draws_succeed_beside_a_thread_that_keeps_recording():
    weight = torch.ones(256, 256, device="cuda")
    probabilities = torch.full((1, 8), 0.125, device="cuda")
    recorded, stop, errors = threading.Event(), threading.Event(), []

    def record():
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                weight @ weight
                while not stop.is_set():
                    if not RECORDING_LOCK.acquire(blocking=False):
                        continue
                    try:
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin(capture_error_mode="thread_local")
                        for _ in range(50):
                            weight @ weight
                        graph.capture_end()
                        recorded.set()
                    finally:
                        RECORDING_LOCK.release()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
            recorded.set()

    recorder = threading.Thread(target=record)
    recorder.start()
    try:
        assert recorded.wait(30)
        for _ in range(200):
            with recordings_held_off():
                torch.nn.LSTM(64, 64, device="cuda")
                torch.multinomial(probabilities, 1)
    finally:
        stop.set()
        recorder.join(30)
    assert not errors
