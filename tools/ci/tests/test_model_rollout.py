from types import SimpleNamespace

import numpy as np
import pytest

from tools.ci.model_rollout import Rollout, Sample, split_version, verify

V1, V2 = "acme/classifier-v1", "acme/classifier-v2"


def rollout_with(samples: list[Sample]) -> Rollout:
    rollout = Rollout("http://gateway", "http://config", None, "acme/classifier", V1, V2)
    rollout.marks = {"baseline": 0.0, "warmup": 10.0, "switched": 15.0, "rolled_back": 25.0, "end": 35.0}
    rollout.samples = samples
    return rollout


def steady(latency_s: float = 0.01, *, rollback_to: str = V1, error_at: float | None = None) -> list[Sample]:
    samples = []
    for tenth in range(350):
        started = tenth / 10
        version = V2 if 17.0 <= started < 27.0 else (V1 if started < 17.0 else rollback_to)
        error = "ProvisioningError: loading" if error_at is not None and started == error_at else None
        samples.append(Sample(started, latency_s, None if error else version, error))
    return samples


def test_a_clean_rollout_passes() -> None:
    report = rollout_with(steady()).report()
    verify(report)
    assert report["phases"]["switched"]["served"] == {V1: 20, V2: 80}
    assert report["phases"]["rolled_back"]["p99_ms"] == pytest.approx(10.0)
    assert report["per_second"][0] == {
        "second": 0,
        "requests": 10,
        "failed": 0,
        "p50_ms": 10.0,
        "p99_ms": 10.0,
        "served": {V1: 10},
    }


def test_a_failed_request_fails_the_rollout() -> None:
    with pytest.raises(RuntimeError, match="1 failed requests"):
        verify(rollout_with(steady(error_at=20.0)).report())


def test_a_response_from_neither_version_fails_the_rollout() -> None:
    samples = steady()
    samples[200] = Sample(20.0, 0.01, None, None)
    with pytest.raises(RuntimeError, match="matching neither version"):
        verify(rollout_with(samples).report())


def test_a_switch_that_never_lands_fails_the_rollout() -> None:
    samples = [Sample(s.started, s.latency_s, V1, None) for s in steady()]
    with pytest.raises(RuntimeError, match="before rolled_back"):
        verify(rollout_with(samples).report())


def test_a_run_with_no_requests_at_the_end_fails_the_rollout() -> None:
    samples = [s for s in steady() if s.started < 30.0]
    with pytest.raises(RuntimeError, match="before end served nothing"):
        verify(rollout_with(samples).report())


def test_a_rollback_that_never_lands_fails_the_rollout() -> None:
    with pytest.raises(RuntimeError, match="before end served"):
        verify(rollout_with(steady(rollback_to=V2)).report())


def test_a_p99_spike_after_the_switch_fails_the_rollout() -> None:
    samples = steady()
    samples[200] = Sample(20.0, 2.0, V2, None)
    samples[201] = Sample(20.1, 2.0, V2, None)
    with pytest.raises(RuntimeError, match="switched p99"):
        verify(rollout_with(samples).report())


def test_responses_are_attributed_by_their_output() -> None:
    rollout = rollout_with([])
    rollout.references = {
        V1: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        V2: np.array([0.0, 1.0, 0.0], dtype=np.float32),
    }
    assert rollout.classify(np.array([1.0, 0.001, 0.0], dtype=np.float32)) == V1
    assert rollout.classify(np.array([0.0, 2.0, 0.0], dtype=np.float32)) == V2
    assert rollout.classify(np.array([1.0, 1.0, 0.0], dtype=np.float32)) is None
    assert rollout.classify(np.zeros(3, dtype=np.float32)) is None
    rollout.references = {V1: np.ones(4, dtype=np.float32), V2: np.ones(2, dtype=np.float32)}
    assert rollout.classify(np.ones(2, dtype=np.float32)) == V2


def test_a_run_whose_baseline_failed_reports_instead_of_crashing() -> None:
    samples = [Sample(s.started, s.latency_s, None, "ServerError: down") if s.started < 10.0 else s for s in steady()]
    with pytest.raises(RuntimeError, match="no baseline request succeeded"):
        verify(rollout_with(samples).report())


def test_a_version_is_a_model_or_one_of_its_loras() -> None:
    assert split_version("acme/classifier-v1") == ("acme/classifier-v1", None)
    assert split_version("acme/policy:fast?lora=v8") == ("acme/policy:fast", "v8")


def test_a_lora_switch_is_applied_once_the_gateway_lists_the_lora() -> None:
    rollout = rollout_with([])
    answers = iter([{"aliases": [rollout.alias], "alias_loras": {rollout.alias: lora}} for lora in ("v7", "v8")])
    client = SimpleNamespace(get_model=lambda model: next(answers))
    assert rollout.wait_applied(client, "acme/policy?lora=v8") >= 0.25
    assert next(answers, None) is None
