"""Check the Python locks against the OSV advisory database.

GitHub's dependency alerts read uv.lock but not the pylock.toml files that the
server images install. This covers both. A critical or high advisory fails the
check unless python-advisories.toml names it, for that package, with a reason.
So does an advisory whose severity is not known.
An entry that no lock needs any more fails too, so the list cannot go stale.

Only public package names and versions are sent to the OSV API.
"""
# ruff: noqa: INP001 - repository command modules use namespace packages

from __future__ import annotations

import argparse
import json
import math
import time
import tomllib
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
POLICY = Path("python-advisories.toml")
OSV = "https://api.osv.dev/v1"
BATCH = 500
ATTEMPTS = 4
BLOCKING = {"CRITICAL", "HIGH", "UNKNOWN"}
CVSS3_RATINGS = {"CRITICAL": 9.0, "HIGH": 7.0, "MODERATE": 4.0}
# Weights of the CVSS v3 base metrics.
CVSS3_WEIGHTS = {
    "AV": {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2},
    "AC": {"L": 0.77, "H": 0.44},
    "PR": {"N": 0.85, "L": 0.62, "H": 0.27},
    "UI": {"N": 0.85, "R": 0.62},
    "C": {"H": 0.56, "L": 0.22, "N": 0.0},
    "I": {"H": 0.56, "L": 0.22, "N": 0.0},
    "A": {"H": 0.56, "L": 0.22, "N": 0.0},
}
CVSS3_WEIGHTS_CHANGED_SCOPE = {"L": 0.68, "H": 0.5}

Package = tuple[str, str]


def lock_paths(root: Path) -> list[Path]:
    return [root / "uv.lock", *sorted((root / "packages/sie_server/bundle-locks").glob("*/pylock.toml"))]


def locked_packages(paths: Iterable[Path], root: Path) -> dict[Package, list[str]]:
    """Map each external package version to the locks that hold it."""
    result: dict[Package, list[str]] = {}
    for path in paths:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        for row in data.get("packages", data.get("package", [])):
            source = row.get("source", {})
            if "version" not in row or "editable" in source or "virtual" in source:
                continue
            # Advisories name public versions: 2.9.1+cpu is 2.9.1.
            package = (row["name"], row["version"].partition("+")[0])
            result.setdefault(package, []).append(str(path.relative_to(root)))
    return result


def read_policy(path: Path) -> dict[tuple[str, str], str]:
    """Return the reason for each accepted (advisory, package) pair."""
    result = {}
    for entry in tomllib.loads(path.read_text(encoding="utf-8")).get("ignore", []):
        reason = entry.get("reason", "").strip()
        if not entry.get("ids") or not entry.get("packages") or not reason:
            raise ValueError("each ignore entry needs ids, packages and a reason")
        for advisory in entry["ids"]:
            for package in entry["packages"]:
                if (advisory, package) in result:
                    raise ValueError(f"duplicate ignore entry: {advisory} {package}")
                result[advisory, package] = reason
    return result


def request(path: str, body: object | None = None) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode()
    call = Request(f"{OSV}/{path}", data=data, headers={"Content-Type": "application/json"})  # noqa: S310 - fixed HTTPS host
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urlopen(call, timeout=20) as response:  # noqa: S310 - fixed HTTPS host
                return json.load(response)
        except OSError:  # URLError, HTTPError and timeouts
            if attempt == ATTEMPTS:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def cvss3_score(vector: str) -> float:
    """Return the base score of a CVSS v3 vector, as section 7.1 of the specification defines it."""
    metrics = dict(part.split(":", 1) for part in vector.split("/"))
    changed = metrics["S"] == "C"
    weight = {name: values[metrics[name]] for name, values in CVSS3_WEIGHTS.items()}
    if changed:
        weight["PR"] = CVSS3_WEIGHTS_CHANGED_SCOPE.get(metrics["PR"], weight["PR"])
    base = 1 - (1 - weight["C"]) * (1 - weight["I"]) * (1 - weight["A"])
    impact = 7.52 * (base - 0.029) - 3.25 * (base - 0.02) ** 15 if changed else 6.42 * base
    if impact <= 0:
        return 0.0
    exploitability = 8.22 * weight["AV"] * weight["AC"] * weight["PR"] * weight["UI"]
    score = min(10.0, (1.08 if changed else 1.0) * (impact + exploitability))
    # Round up to one decimal, without the error of binary fractions.
    return math.ceil(round(score * 100_000) / 10_000) / 10


def severity(record: Mapping[str, Any]) -> str:
    """Return the reviewed severity of an OSV record, else the one its CVSS v3 score gives."""
    stated = (record.get("database_specific") or {}).get("severity")
    if stated:
        return stated
    vectors = [row["score"] for row in record.get("severity") or [] if row["type"] == "CVSS_V3"]
    if not vectors:
        return "UNKNOWN"
    score = max(cvss3_score(vector) for vector in vectors)
    return next((name for name, lowest in CVSS3_RATINGS.items() if score >= lowest), "LOW")


def merge_aliases(records: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Return one severity for each advisory, under its GHSA name if it has one.

    GHSA records carry a reviewed severity, so they win over a PYSEC record of the
    same advisory. Many PYSEC records have no GHSA record that matches the version.
    """
    result: dict[str, str] = {}
    known: set[str] = set()
    for record in sorted(records, key=lambda row: (not row["id"].startswith("GHSA-"), row["id"])):
        names = [record["id"], *record.get("aliases", [])]
        if record.get("withdrawn") or not known.isdisjoint(names):
            continue
        known.update(names)
        name = next((name for name in names if name.startswith("GHSA-")), record["id"])
        result[name] = severity(record)
    return result


def fetch_findings(packages: Iterable[Package]) -> dict[Package, dict[str, str]]:
    """Return the severity of every advisory for each package version."""
    ordered = sorted(packages)
    found: dict[Package, list[str]] = {}
    for start in range(0, len(ordered), BATCH):
        batch = ordered[start : start + BATCH]
        queries = [{"package": {"name": name, "ecosystem": "PyPI"}, "version": version} for name, version in batch]
        results = request("querybatch", {"queries": queries})["results"]
        if len(results) != len(batch):
            raise ValueError("OSV answered a different number of queries")
        for package, result in zip(batch, results, strict=True):
            if result.get("next_page_token"):
                raise ValueError(f"OSV returned a partial result for {package[0]}")
            found[package] = [row["id"] for row in result.get("vulns", [])]
    ids = sorted({advisory for advisories in found.values() for advisory in advisories})
    with ThreadPoolExecutor(16) as pool:
        details = dict(zip(ids, pool.map(lambda advisory: request(f"vulns/{advisory}"), ids), strict=True))
    return {
        package: merge_aliases(details[advisory] for advisory in advisories) for package, advisories in found.items()
    }


def evaluate(
    packages: Mapping[Package, list[str]],
    findings: Mapping[Package, Mapping[str, str]],
    policy: Mapping[tuple[str, str], str],
) -> list[str]:
    """Return one line for each unexplained advisory and each stale entry."""
    problems = []
    used = set()
    for (name, version), advisories in sorted(findings.items()):
        for advisory, severity in sorted(advisories.items()):
            if severity not in BLOCKING:
                continue
            if (advisory, name) in policy:
                used.add((advisory, name))
                continue
            problems.append(f"{severity} {advisory} {name} {version} in {', '.join(packages[name, version])}")
    problems += [f"stale ignore entry: {advisory} {name}" for advisory, name in sorted(set(policy) - used)]
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root.resolve()
    policy = read_policy(root / POLICY)
    packages = locked_packages(lock_paths(root), root)
    problems = evaluate(packages, fetch_findings(packages), policy)
    for problem in problems:
        print(problem)
    print(f"{len(packages)} package versions checked, {len(policy)} accepted advisories, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
