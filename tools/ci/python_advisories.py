"""Check the Python locks against the OSV advisory database.

GitHub's dependency alerts read uv.lock but not the pylock.toml files that the
server images install. This covers both. A critical or high advisory fails the
check unless python-advisories.toml names it, for that package, with a reason.
An entry that no lock needs any more fails too, so the list cannot go stale.

Only public package names and versions are sent to the OSV API.
"""
# ruff: noqa: INP001 - repository command modules use namespace packages

from __future__ import annotations

import argparse
import json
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
BLOCKING = {"CRITICAL", "HIGH"}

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


def fetch_findings(packages: Iterable[Package]) -> dict[Package, dict[str, str]]:
    """Return the severity of every reviewed advisory for each package version."""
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
            # GHSA records carry the reviewed severity; PYSEC records alias them.
            found[package] = [row["id"] for row in result.get("vulns", []) if row["id"].startswith("GHSA-")]
    ids = sorted({advisory for advisories in found.values() for advisory in advisories})
    with ThreadPoolExecutor(16) as pool:
        details = dict(zip(ids, pool.map(lambda advisory: request(f"vulns/{advisory}"), ids), strict=True))
    return {
        package: {
            advisory: details[advisory].get("database_specific", {}).get("severity", "UNKNOWN")
            for advisory in advisories
            if not details[advisory].get("withdrawn")
        }
        for package, advisories in found.items()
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
