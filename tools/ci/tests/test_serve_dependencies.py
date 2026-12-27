"""``mise run serve`` must install the dependencies of the models that the server then selects."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
MISE = """#!/bin/bash
shift 2
case "$*" in
  *resolve-deps*) shift 9; printf '%s\\n' "$@" > "$CAPTURE" ;;
  python\\ *) echo cuda12 ;;
esac
"""


def _selection(tmp_path: Path, args: list[str], env: dict[str, str]) -> list[str]:
    """The arguments ``serve.bash`` passes to ``sie-server resolve-deps``."""
    stub = tmp_path / "bin/mise"
    stub.parent.mkdir()
    stub.write_text(MISE)
    stub.chmod(0o755)
    capture = tmp_path / "arguments.txt"
    clean = {name: value for name, value in os.environ.items() if not name.startswith("SIE_")}
    subprocess.run(  # noqa: S603
        ["/bin/bash", "tools/mise_tasks/serve.bash", *args],
        cwd=ROOT,
        env={**clean, **env, "PATH": f"{stub.parent}:{os.environ['PATH']}", "CAPTURE": str(capture)},
        check=True,
        capture_output=True,
        timeout=60,
    )
    return capture.read_text().splitlines()


@pytest.mark.parametrize(
    ("args", "env", "expected"),
    [
        ([], {}, ["-b", "default"]),
        ([], {"SIE_MODEL_FILTER": "org/one,org/two"}, ["-m", "org/one,org/two"]),
        ([], {"SIE_MODEL_FILTER": ""}, ["-b", "default"]),
        ([], {"SIE_MODEL_FILTER": "  "}, ["-b", "default"]),
        (["-m", "org/two"], {"SIE_MODEL_FILTER": "org/one"}, ["-m", "org/two"]),
        (["--models=org/two"], {"SIE_MODEL_FILTER": "org/one"}, ["-m", "org/two"]),
        (["-m", ""], {"SIE_MODEL_FILTER": "org/one"}, ["-b", "default"]),
        (["-b", "sglang"], {"SIE_MODEL_FILTER": "org/one"}, ["-b", "sglang"]),
        (["--bundle=sglang"], {"SIE_MODEL_FILTER": "org/one"}, ["-b", "sglang"]),
    ],
)
def test_the_dependencies_follow_the_selection_of_the_server(
    tmp_path: Path, args: list[str], env: dict[str, str], expected: list[str]
) -> None:
    assert _selection(tmp_path, args, env) == expected


@pytest.mark.parametrize(
    ("args", "models_dir", "expected"),
    [
        ([], "/own", ["--models-dir", "/own"]),
        (["--models-dir", "/flag"], "/own", ["--models-dir", "/flag"]),
        (["--models-dir=/flag"], "/own", ["--models-dir", "/flag"]),
        (["--models-dir"], "/own", []),
        ([], " ", []),
        ([], "s3://bucket/models", []),
    ],
)
def test_the_models_are_looked_up_in_the_models_folder(
    tmp_path: Path, args: list[str], models_dir: str, expected: list[str]
) -> None:
    env = {"SIE_MODEL_FILTER": "org/one", "SIE_MODELS_DIR": models_dir}

    assert _selection(tmp_path, args, env) == ["-m", "org/one", *expected]
