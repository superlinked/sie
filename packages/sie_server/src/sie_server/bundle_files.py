"""Fail when the files that installed distributions share are a mix, or from the wrong one.

Two wheels of one bundle can contain the same paths with different content. The
installer writes wheels in parallel, so each shared file can come from either
one, and a mix can break an import that works with the files of one wheel alone.
`--winner` names a distribution whose files must win wherever it is installed.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.metadata
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path


def recorded_files(installed: Path) -> dict[str, dict[str, str]]:
    """Map each installed path to the SHA-256 that every distribution recorded for it."""
    files: dict[str, dict[str, str]] = defaultdict(dict)
    for dist in importlib.metadata.distributions(path=[str(installed)]):
        name = dist.metadata["Name"]
        for path, recorded, *_ in csv.reader((dist.read_text("RECORD") or "").splitlines()):
            if recorded.startswith("sha256="):
                files[path][name] = recorded.removeprefix("sha256=")
    return files


def _digest(path: Path) -> str:
    if not path.is_file():
        return "missing"
    return base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()


def mixed_files(installed: Path, winner: str = "") -> list[str]:
    """Describe each group of distributions whose shared files do not all come from one of them.

    In a group with `winner`, they must all come from `winner`.
    """
    groups: dict[tuple[str, ...], dict[str, dict[str, str]]] = defaultdict(dict)
    for path, owners in recorded_files(installed).items():
        if len(set(owners.values())) > 1:
            groups[tuple(sorted(owners))][path] = owners
    problems = []
    for names, files in sorted(groups.items()):
        actual = {path: _digest(installed / path) for path in files}
        matching = {name: sum(files[path][name] == actual[path] for path in files) for name in names}
        if matching.get(winner, max(matching.values())) < len(files):
            counts = ", ".join(f"{count} from {name}" for name, count in matching.items())
            problems.append(f"{len(files)} files differ between {' and '.join(names)}; installed: {counts}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installed", type=Path)
    parser.add_argument("--winner", default="")
    args = parser.parse_args(argv)
    if problems := mixed_files(args.installed, args.winner):
        raise SystemExit("shared files do not all come from the right distribution:\n" + "\n".join(problems))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
