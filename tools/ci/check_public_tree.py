#!/usr/bin/env python3
"""Reject unresolvable references, and files that tools would load by name from the repository root."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = (
    b"superlinked/" + b"sie-" + b"internal",
    b"sie-" + b"internal#",
    b"packages/" + b"sie_admin",
    b"packages/" + b"sie_bench",
    b"packages/" + b"sie_tools",
    b"packages/" + b"sie_cloud",
    b"tools/" + b"internal_python",
)
# Python, mise and npm load these by name, so a release or CI step could run them without naming them.
AMBIENT = re.compile(
    r"[^/]+\.(py|pyc|pyd|so|pth)"  # a module in the repository root
    r"|(?!integrations/)[^/]+/__init__\.[^/]+"  # a package in the repository root, including tools
    r"|\.?mise(rc)?([./-].*)?|\.config/mise.*|\.tool-versions"  # mise configuration or tasks
    r"|\.npmrc"
    r"|(\.github|tools/ci|tools/mise_tasks)/(.*/)?\..*"  # a hidden file next to the release code
)
ARCHIVE_GENERATED_DIRS = {
    ".git",
    ".cache",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "target",
}


def candidate_paths() -> list[Path]:
    """Return tracked and non-ignored untracked files for local and CI checks."""
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],  # noqa: S607
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
    )
    if result.returncode == 0:
        return [REPOSITORY_ROOT / item.decode() for item in result.stdout.split(b"\0") if item]
    return sorted(
        path
        for path in REPOSITORY_ROOT.rglob("*")
        if path.is_file()
        and not ARCHIVE_GENERATED_DIRS.intersection(path.relative_to(REPOSITORY_ROOT).parts)
        and "deploy/helm/sie-cluster/charts" not in path.as_posix()
    )


def violations(paths: list[Path]) -> list[str]:
    findings: list[str] = []
    for path in paths:
        if not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        for line_number, line in enumerate(data.splitlines(), start=1):
            for forbidden in FORBIDDEN:
                if forbidden in line:
                    findings.append(
                        f"{path.relative_to(REPOSITORY_ROOT)}:{line_number}: forbidden public-tree reference"
                    )
                    break
    return findings


def ambient_files(paths: list[Path]) -> list[str]:
    names = [path.relative_to(REPOSITORY_ROOT).as_posix() for path in paths]
    # A link to a directory is one tracked path, but Python imports it as a package.
    links = [path.name for path in paths if path.parent == REPOSITORY_ROOT and path.is_symlink() and path.is_dir()]
    return [
        f"{name}: not allowed, because a tool would load it without being told to"
        for name in [*(name for name in names if name != "mise.toml" and AMBIENT.fullmatch(name)), *links]
    ]


def main() -> int:
    paths = candidate_paths()
    findings = violations(paths) + ambient_files(paths)
    if findings:
        print("\n".join(findings))
        return 1
    print("Public-tree check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
