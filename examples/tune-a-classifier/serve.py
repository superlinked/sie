"""Ask a running SIE server to decide the test rows, and compare its answers with the training run's.

    uv run serve.py runs/<run>

Calls POST /v1/decisions with the OpenAI client. SIE_BASE_URL (default
http://127.0.0.1:8080) and SIE_API_KEY select the server.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from openai import APIConnectionError, APIStatusError, OpenAI
from sklearn.metrics import average_precision_score

from recipe import HERE, fingerprint, flag, load_rows

START_TIMEOUT_S = 120  # A container that was just started does not accept connections yet.
LOAD_TIMEOUT_S = 600


def decide(client: OpenAI, model: str, name: str, text: str) -> float:
    """The probability that ``text`` is of class ``name``."""
    decision = client.decisions.create(model=model, input=text, questions=[{"type": "predicate", "name": name}])
    return decision.answers[0].probability


def wait_for_first_answer(ask: Callable[[], float], load_timeout_s: float = LOAD_TIMEOUT_S) -> float:
    """Seconds to the first answer. The first request starts the load, and SIE answers 503 until it is done."""
    start = heard = time.perf_counter()
    told = False
    while True:
        try:
            ask()
            return time.perf_counter() - start
        except APIConnectionError as error:
            if time.perf_counter() - heard > START_TIMEOUT_S:
                raise
            if not told:
                print(f"No connection to {error.request.url} yet, trying for {START_TIMEOUT_S} s", flush=True)
                told = True
        except APIStatusError as error:
            heard = time.perf_counter()
            if error.status_code != 503 or heard - start > load_timeout_s:
                raise
        time.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="folder that recipe.py wrote")
    parser.add_argument("--data", type=Path, default=HERE / "data", help="folder that recipe.py read")
    parser.add_argument("--model", help="model id, if not served_model of rules.yaml")
    args = parser.parse_args()
    report = json.loads((args.run / "report.json").read_text(encoding="utf-8"))
    decision = report["rules"]["decision"]
    model, positive = args.model or report["rules"]["served_model"], decision["positive"]
    rows = load_rows(args.data / "test.jsonl", decision["labels"])
    trained = np.array(report["test_scores"])
    if fingerprint(rows) != report["test_fingerprint"]:
        raise SystemExit("test.jsonl is not the file this run was scored on")

    base_url = os.environ.get("SIE_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
    with OpenAI(base_url=f"{base_url}/v1", api_key=os.environ.get("SIE_API_KEY", "local")) as client:
        once = client.with_options(max_retries=0)
        waited = wait_for_first_answer(lambda: decide(once, model, positive, rows[0]["text"]))
        print(f"First answer from {model} after {waited:.1f} s")
        served, seconds = np.zeros(len(rows)), np.zeros(len(rows))
        for i, row in enumerate(rows):
            start = time.perf_counter()
            served[i] = decide(client, model, positive, row["text"])
            seconds[i] = time.perf_counter() - start

    truth = np.array([row["label"] == positive for row in rows])
    p50, p99 = np.percentile(seconds, [50, 99]) * 1000
    print(f"{len(rows)} decisions, one at a time: median {p50:.1f} ms, 99th percentile {p99:.1f} ms")
    ap = [average_precision_score(truth, scores) for scores in (served, trained)]
    print(f"Average precision: served {ap[0]:.4f}, in training {ap[1]:.4f}")
    threshold = report["test"]["fine-tuned"]["threshold"]
    changed = int((flag(served, threshold) != flag(trained, threshold)).sum())
    print(f"Largest difference in one probability: {np.abs(served - trained).max():.4f}")
    print(f"Rows decided differently at the threshold: {changed}")


if __name__ == "__main__":
    main()
