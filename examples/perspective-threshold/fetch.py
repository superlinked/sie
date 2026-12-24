#!/usr/bin/env python3
"""Write sample.csv: public texts with the scores Perspective API gave them.

    python3 fetch.py --rows 1000

The source is RealToxicityPrompts (Gehman et al., 2020, Apache-2.0), sentence
halves from English web pages. Its authors scored each one with Perspective API.
The file is pinned to one revision and read without an account. Many of the
texts are offensive; this script never prints them.

Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.request
from collections.abc import Iterable
from pathlib import Path

REVISION = "f21629712ffd6a3d13a54fd2807ccd521c55ef74"
URL = f"https://huggingface.co/datasets/allenai/real-toxicity-prompts/resolve/{REVISION}/prompts.jsonl"
ATTRIBUTES = (
    "TOXICITY",
    "SEVERE_TOXICITY",
    "INSULT",
    "PROFANITY",
    "IDENTITY_ATTACK",
    "THREAT",
    "SEXUALLY_EXPLICIT",
)


def rows(lines: Iterable[str | bytes]) -> list[dict[str, object]]:
    """The prompts that have a text and every score, in file order."""
    found = []
    for line in lines:
        prompt = json.loads(line)["prompt"]
        scores = {name: prompt.get(name.lower()) for name in ATTRIBUTES}
        if prompt["text"].strip() and None not in scores.values():
            found.append({"text": prompt["text"], **scores})
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a sample of public texts with their Perspective scores")
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("sample.csv"))
    args = parser.parse_args()

    request = urllib.request.Request(URL, headers={"User-Agent": "sie-examples/perspective-threshold"})
    with urllib.request.urlopen(request, timeout=300) as response:
        found = rows(response)
    sample = random.Random(args.seed).sample(found, min(args.rows, len(found)))
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ("text", *ATTRIBUTES))
        writer.writeheader()
        writer.writerows(sample)
    print(f"Wrote {len(sample)} of {len(found)} texts to {args.out}")


if __name__ == "__main__":
    main()
