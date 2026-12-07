"""Publish a model version behind an alias and roll it back under steady load.

Drives the sequence in ``docs/model-version-rollout.md`` against a running
gateway and sie-config: both versions are already in the catalog, the alias
points at ``v1``, ``v2`` is warmed by its own id, the alias moves to ``v2`` and
then back to ``v1``. A version is a model id, or ``model?lora=name`` for a LoRA of
one loaded model, by the served name that the gateway lists. Concurrent clients
send encode requests through the alias the whole time without the SDK's capacity
retries, so every refusal counts as a failed request, a LoRA that is not resident
included. The report holds per-phase and per-second latency percentiles and which
version served each request.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sie_sdk import LoraLoadingError, SIEClient
from sie_sdk.client import sync as sdk

PROBE = {"text": "a steady request during a model version rollout"}
APPLY_TIMEOUT_S = 120.0
WARM_TIMEOUT_S = 900.0
MATCH_COSINE = 0.999


def split_version(version: str) -> tuple[str, str | None]:
    model, _, lora = version.partition("?lora=")
    return model, lora or None


@dataclass
class Sample:
    started: float
    latency_s: float
    version: str | None
    error: str | None


@dataclass
class Rollout:
    gateway_url: str
    config_url: str
    admin_token: str | None
    alias: str
    v1: str
    v2: str
    concurrency: int = 4
    phase_s: float = 10.0
    samples: list[Sample] = field(default_factory=list)
    marks: dict[str, float] = field(default_factory=dict)
    references: dict[str, np.ndarray] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    stop: threading.Event = field(default_factory=threading.Event)

    def put_alias(self, target: str) -> dict:
        url = f"{self.config_url}/v1/configs/aliases/{urllib.parse.quote(self.alias, safe='/')}"
        request = urllib.request.Request(url, data=json.dumps({"target": target}).encode(), method="PUT")
        request.add_header("Content-Type", "application/json")
        if self.admin_token:
            request.add_header("Authorization", f"Bearer {self.admin_token}")
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    def wait_applied(self, client: SIEClient, target: str) -> float:
        """Seconds until the gateway lists ``alias`` on ``target``."""
        model, lora = split_version(target)
        started = time.monotonic()
        while time.monotonic() - started < APPLY_TIMEOUT_S:
            info = client.get_model(model)
            if self.alias in info.get("aliases", []) and info.get("alias_loras", {}).get(self.alias) == lora:
                return time.monotonic() - started
            time.sleep(0.25)
        raise RuntimeError(f"gateway did not apply alias {self.alias} -> {target} within {APPLY_TIMEOUT_S:.0f}s")

    def warm(self, client: SIEClient, version: str) -> float:
        started = time.monotonic()
        model, lora = split_version(version)
        while True:
            try:
                result = client.encode(
                    model,
                    PROBE,
                    output_types=["dense"],
                    options=None if lora is None else {"lora": lora},
                    wait_for_capacity=True,
                    provision_timeout_s=WARM_TIMEOUT_S,
                )
                break
            except LoraLoadingError:
                if time.monotonic() - started > WARM_TIMEOUT_S:
                    raise
                time.sleep(1)
        # Replaced, not mutated: load threads classify against the mapping
        # they read, which must not change under them.
        self.references = {**self.references, version: np.asarray(result["dense"], dtype=np.float32)}
        return time.monotonic() - started

    def classify(self, vector: np.ndarray) -> str | None:
        """The version whose reference output this response matches, if exactly one does.

        GPU kernels can differ slightly between batch shapes, so a match is a
        cosine similarity of at least ``MATCH_COSINE`` rather than equality.
        """
        matches = []
        references = self.references
        for version, reference in references.items():
            norm = float(np.linalg.norm(reference) * np.linalg.norm(vector))
            if reference.shape == vector.shape and norm > 0 and float(reference @ vector) / norm >= MATCH_COSINE:
                matches.append(version)
        return matches[0] if len(matches) == 1 else None

    def load(self) -> None:
        with SIEClient(self.gateway_url, timeout_s=60) as client:
            while not self.stop.is_set():
                started = time.monotonic()
                version = error = None
                try:
                    result = client.encode(self.alias, PROBE, output_types=["dense"], wait_for_capacity=False)
                    version = self.classify(np.asarray(result["dense"], dtype=np.float32))
                except Exception as exc:  # noqa: BLE001 -- every failure is recorded and reported
                    error = f"{type(exc).__name__}: {exc}"[:300]
                with self.lock:
                    self.samples.append(Sample(started, time.monotonic() - started, version, error))

    def run(self) -> dict:
        # The SDK retries LORA_LOADING whatever its capacity settings, which would hide a cold LoRA.
        sdk.LORA_LOADING_MAX_RETRIES = 0
        with SIEClient(self.gateway_url, timeout_s=60) as client:
            self.put_alias(self.v1)
            self.wait_applied(client, self.v1)
            self.warm(client, self.v1)
            workers = [threading.Thread(target=self.load, daemon=True) for _ in range(self.concurrency)]
            self.marks["baseline"] = time.monotonic()
            for worker in workers:
                worker.start()
            try:
                time.sleep(self.phase_s)
                self.marks["warmup"] = time.monotonic()
                warm_v2_s = self.warm(client, self.v2)
                time.sleep(self.phase_s / 2)
                self.marks["switched"] = time.monotonic()
                switch = self.put_alias(self.v2)
                switch_applied_s = self.wait_applied(client, self.v2)
                time.sleep(self.phase_s)
                self.marks["rolled_back"] = time.monotonic()
                rollback = self.put_alias(self.v1)
                rollback_applied_s = self.wait_applied(client, self.v1)
                time.sleep(self.phase_s)
            finally:
                self.marks["end"] = time.monotonic()
                self.stop.set()
                for worker in workers:
                    worker.join(timeout=90)
        return self.report(
            warm_v2_s=warm_v2_s,
            switch_applied_s=switch_applied_s,
            rollback_applied_s=rollback_applied_s,
            switch_epoch=switch["epoch"],
            rollback_epoch=rollback["epoch"],
        )

    def report(self, **timings: float) -> dict:
        origin = self.marks["baseline"]
        order = ["baseline", "warmup", "switched", "rolled_back", "end"]
        phases = {}
        for name, end in itertools.pairwise(order):
            phases[name] = summarize(s for s in self.samples if self.marks[name] <= s.started < self.marks[end])
        seconds = {}
        for sample in self.samples:
            seconds.setdefault(int(sample.started - origin), []).append(sample)
        per_second = [{"second": second, **summarize(group)} for second, group in sorted(seconds.items())]
        return {
            "alias": self.alias,
            "v1": self.v1,
            "v2": self.v2,
            "concurrency": self.concurrency,
            "phase_marks_s": {name: round(mark - origin, 3) for name, mark in self.marks.items()},
            "timings_s": {
                name: round(value, 3) if isinstance(value, float) else value for name, value in timings.items()
            },
            "failed": sum(1 for s in self.samples if s.error),
            "errors": sorted({s.error for s in self.samples if s.error})[:10],
            "phases": phases,
            "per_second": per_second,
        }


def summarize(samples: Iterable[Sample]) -> dict:
    samples = list(samples)
    ok = [s.latency_s for s in samples if s.error is None]
    served: dict[str, int] = {}
    for sample in samples:
        if sample.error is None:
            served[sample.version or "unknown"] = served.get(sample.version or "unknown", 0) + 1
    percentiles = (
        {f"p{q}_ms": round(float(np.percentile(ok, q)) * 1000, 2) for q in (50, 99)}
        if ok
        else {"p50_ms": None, "p99_ms": None}
    )
    return {"requests": len(samples), "failed": len(samples) - len(ok), **percentiles, "served": served}


def verify(report: dict, *, p99_factor: float = 3.0, p99_slack_ms: float = 250.0) -> None:
    """Refuse a rollout with a failed request, the wrong version or a p99 spike outside warm-up."""
    problems = []
    if report["failed"]:
        problems.append(f"{report['failed']} failed requests: {report['errors']}")
    phases = report["phases"]
    v1, v2 = report["v1"], report["v2"]
    if set(phases["baseline"]["served"]) != {v1}:
        problems.append(f"baseline served {phases['baseline']['served']}, expected only {v1}")
    if v2 not in phases["switched"]["served"]:
        problems.append(f"no request reached {v2} after the switch: {phases['switched']['served']}")
    unknown = {name: phase["served"]["unknown"] for name, phase in phases.items() if "unknown" in phase["served"]}
    if unknown:
        problems.append(f"responses matching neither version: {unknown}")
    marks = report["phase_marks_s"]
    for mark, expected in (("rolled_back", v2), ("end", v1)):
        tail = {
            version
            for second in report["per_second"]
            if marks[mark] - 3 <= second["second"] < marks[mark] - 1
            for version in second["served"]
        }
        if tail != {expected}:
            problems.append(f"the last seconds before {mark} served {tail or 'nothing'}, expected only {expected}")
    baseline_p99 = phases["baseline"]["p99_ms"]
    if baseline_p99 is None:
        problems.append("no baseline request succeeded, so there is no p99 to compare against")
    else:
        limit = max(baseline_p99 * p99_factor, baseline_p99 + p99_slack_ms)
        for name in ("switched", "rolled_back"):
            if phases[name]["p99_ms"] is None or phases[name]["p99_ms"] > limit:
                problems.append(f"{name} p99 {phases[name]['p99_ms']} ms exceeds {limit:.1f} ms")
    if problems:
        raise RuntimeError("model rollout failed: " + "; ".join(problems))


def print_report(report: dict) -> None:
    print(f"Rollout {report['alias']}: {report['v1']} -> {report['v2']} -> {report['v1']}")
    print(f"  timings: {report['timings_s']}, failed requests: {report['failed']}")
    for name, phase in report["phases"].items():
        print(
            f"  {name:12s} requests={phase['requests']:6d} failed={phase['failed']} "
            f"p50={phase['p50_ms']} ms p99={phase['p99_ms']} ms served={phase['served']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", required=True, help="gateway base URL")
    parser.add_argument("--config", required=True, help="sie-config base URL")
    parser.add_argument("--alias", required=True)
    parser.add_argument("--v1", required=True, help="the serving version: a model id or model?lora=<served name>")
    parser.add_argument("--v2", required=True, help="the new version: a model id or model?lora=<served name>")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--phase-seconds", type=float, default=30.0)
    parser.add_argument("--report", type=Path, help="write the JSON report here")
    args = parser.parse_args()
    rollout = Rollout(
        gateway_url=args.gateway.rstrip("/"),
        config_url=args.config.rstrip("/"),
        admin_token=os.environ.get("SIE_ADMIN_TOKEN"),
        alias=args.alias,
        v1=args.v1,
        v2=args.v2,
        concurrency=args.concurrency,
        phase_s=args.phase_seconds,
    )
    report = rollout.run()
    if args.report:
        args.report.write_text(json.dumps(report, indent=2))
    print_report(report)
    verify(report)


if __name__ == "__main__":
    main()
