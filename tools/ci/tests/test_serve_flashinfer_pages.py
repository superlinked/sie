"""``mise run serve`` must point uv at every FlashInfer page its bundle's kernels come from."""

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PAGE = "https://flashinfer.ai/whl/{cuda}/flashinfer-jit-cache{suffix}/"

MISE = """#!/bin/bash
shift 2
case "$*" in
  *serve_bundle*) shift 8; exec "$TEST_PYTHON" "$@" ;;
  *resolve-deps*) printf '%s\\n' "$RESOLVED" ;;
  python\\ *) shift; exec "$TEST_PYTHON" "$@" ;;
  *serve*) printf '%s\\n' "$@" > "$CAPTURE" ;;
esac
"""


def _find_links(tmp_path: Path, bundle: str, resolved: str) -> list[str]:
    """The FlashInfer pages ``serve.bash`` passes to uv for ``bundle``."""
    stub = tmp_path / "bin/mise"
    stub.parent.mkdir()
    stub.write_text(MISE)
    stub.chmod(0o755)
    capture = tmp_path / "arguments.txt"
    subprocess.run(  # noqa: S603
        ["/bin/bash", "tools/mise_tasks/serve.bash", "-b", bundle],
        cwd=ROOT,
        env={
            **{name: value for name, value in os.environ.items() if not name.startswith("SIE_")},
            "PATH": f"{stub.parent}:{os.environ['PATH']}",
            "RESOLVED": resolved,
            "CAPTURE": str(capture),
            "TEST_PYTHON": sys.executable,
        },
        check=True,
        capture_output=True,
        timeout=60,
    )
    arguments = capture.read_text().splitlines()
    return [arguments[index + 1] for index, argument in enumerate(arguments) if argument == "--find-links"]


@pytest.mark.parametrize("bundle", ["sglang-cu130", "sglang-qwen4"])
def test_cuda13_bundle_reads_the_page_of_every_locked_wheel(tmp_path: Path, bundle: str) -> None:
    lock = tomllib.loads((ROOT / f"packages/sie_server/bundle-locks/cuda13-{bundle}-amd64/pylock.toml").read_text())
    name = "flashinfer-jit-cache"
    locked = {package["name"].removeprefix(name) for package in lock["packages"] if package["name"].startswith(name)}

    pages = _find_links(tmp_path, bundle, "flashinfer-jit-cache==0.7.4")

    assert len(locked) > 1
    assert {PAGE.format(cuda="cu130", suffix=suffix) for suffix in locked} <= set(pages)


def test_cuda12_bundle_reads_its_single_page(tmp_path: Path) -> None:
    pages = _find_links(tmp_path, "sglang-embedding", "flashinfer-jit-cache==0.6.7.post3")

    assert pages == [PAGE.format(cuda="cu129", suffix="")]


def test_no_page_without_a_pinned_jit_cache(tmp_path: Path) -> None:
    assert _find_links(tmp_path, "sglang-cu130", "flashinfer-python==0.7.4") == []
