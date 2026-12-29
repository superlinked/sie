"""``mise run serve`` must install the dependencies of the models that the server then selects."""

import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from tools.mise_tasks import serve_bundle

ROOT = Path(__file__).resolve().parents[3]
CU130 = "https://download.pytorch.org/whl/cu130"
WITHOUT_SIE = {name: value for name, value in os.environ.items() if not name.startswith("SIE_")}

# Only the choice of the bundle and the read of its platform are real.
MISE = """#!/bin/bash
shift 2
case "$*" in
  *serve_bundle*) shift 8; exec "$TEST_PYTHON" "$@" ;;
  *resolve-deps*) printf '%s\\n' "$@" > "$CAPTURE/resolve"; echo some-requirement ;;
  python\\ *) shift; exec "$TEST_PYTHON" "$@" ;;
  *sie_server.cli\\ serve*) printf '%s\\n' "$@" > "$CAPTURE/server" ;;
esac
"""


def _bundle(tmp_path: Path, args: list[str], env: dict[str, str]) -> tuple[int, str | None]:
    output = tmp_path / "bundle"
    with mock.patch.dict(os.environ, {**WITHOUT_SIE, **env}, clear=True), pytest.raises(SystemExit) as stop:
        serve_bundle.main(output, args)
    return stop.value.code, output.read_text() if output.exists() else None


def _serve(tmp_path: Path, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    stub = tmp_path / "bin/mise"
    stub.parent.mkdir()
    stub.write_text(MISE)
    stub.chmod(0o755)
    path = f"{stub.parent}:{os.environ['PATH']}"
    return subprocess.run(  # noqa: S603
        ["/bin/bash", "tools/mise_tasks/serve.bash", *args],
        cwd=ROOT,
        env={**WITHOUT_SIE, **env, "PATH": path, "CAPTURE": str(tmp_path), "TEST_PYTHON": sys.executable},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize(
    ("args", "env", "bundle"),
    [
        ([], {}, "default"),
        ([], {"SIE_MODEL_FILTER": "Qwen/Qwen3.6-27B"}, "sglang"),
        ([], {"SIE_MODEL_FILTER": "Qwen/Qwen3.6-27B:rtx-pro-6000"}, "sglang"),
        ([], {"SIE_MODEL_FILTER": " "}, "default"),
        ([], {"SIE_MODEL_FILTER": " , "}, "default"),
        (["-m", "Qwen/Qwen3.6-27B"], {"SIE_MODEL_FILTER": "org/unknown"}, "sglang"),
        (["-mQwen/Qwen3.6-27B"], {"SIE_MODEL_FILTER": "org/unknown"}, "sglang"),
        (["--models", "Qwen/Qwen3.6-27B"], {"SIE_MODEL_FILTER": "org/unknown"}, "sglang"),
        (["--models=Qwen/Qwen3.6-27B"], {"SIE_MODEL_FILTER": "org/unknown"}, "sglang"),
        (["-m", ""], {"SIE_MODEL_FILTER": "org/unknown"}, "default"),
        (["-p", "8081", "-b", "sglang"], {"SIE_MODEL_FILTER": "org/unknown"}, "sglang"),
        (["-bsglang"], {"SIE_MODEL_FILTER": "org/unknown"}, "sglang"),
        (["--bundle", "sglang"], {"SIE_MODEL_FILTER": "org/unknown"}, "sglang"),
        (["--bundle=sglang"], {"SIE_MODEL_FILTER": "org/unknown"}, "sglang"),
        ([], {"SIE_BUNDLE": "sglang"}, "sglang"),
        ([], {"SIE_BUNDLE": "sglang", "SIE_MODEL_FILTER": " , "}, "sglang"),
        ([], {"SIE_BUNDLE": "sglang", "SIE_MODEL_FILTER": "sie-fake,Qwen/Qwen3-0.6B"}, "sglang"),
    ],
)
def test_the_bundle_follows_the_selection_of_the_server(
    tmp_path: Path, args: list[str], env: dict[str, str], bundle: str
) -> None:
    assert _bundle(tmp_path, args, env) == (0, bundle)


@pytest.mark.parametrize("variable", [False, True])
def test_the_model_is_looked_up_in_the_models_folder(tmp_path: Path, variable: bool) -> None:
    models = tmp_path / "models"
    models.mkdir()
    packaged = (ROOT / "packages/sie_server/models/Qwen__Qwen3-0.6B.yaml").read_text()
    (models / "own.yaml").write_text(packaged.replace("sie_id: Qwen/Qwen3-0.6B", "sie_id: org/own"))
    args = [] if variable else ["--models-dir", str(models)]
    env = {"SIE_MODELS_DIR": str(models)} if variable else {}

    assert _bundle(tmp_path, args, {"SIE_MODEL_FILTER": "org/own", **env}) == (0, "sglang")


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [
        (["-b"], 2, "requires an argument"),
        (["--unknown"], 2, "No such option"),
        (["-m", "org/unknown"], 1, "No bundle found covering models: org/unknown"),
        (["-b", "sglang", "-m", "BAAI/bge-m3"], 1, "Cannot specify both --bundle and --models"),
    ],
)
def test_a_wrong_selection_names_no_bundle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], args: list[str], code: int, message: str
) -> None:
    assert _bundle(tmp_path, args, {}) == (code, None)
    assert message in capsys.readouterr().err


def test_the_pool_of_the_server_limits_the_bundles(tmp_path: Path) -> None:
    assert _bundle(tmp_path, ["-m", "BAAI/bge-m3"], {"SIE_POOL": "no-such-pool"}) == (1, None)


@pytest.mark.parametrize(
    ("model", "bundle", "cuda13"),
    [("PelaAI/KnowLine-4B-Gen5.5", "sglang-cu130", True), ("Qwen/Qwen3.6-27B", "sglang", False)],
)
def test_the_script_installs_the_bundle_and_starts_the_server(
    tmp_path: Path, model: str, bundle: str, cuda13: bool
) -> None:
    result = _serve(tmp_path, ["--local-cache", "a b"], {"SIE_MODEL_FILTER": model})

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "resolve").read_text().splitlines()[-2:] == ["-b", bundle]
    server = (tmp_path / "server").read_text().splitlines()
    assert server[server.index("serve") + 1 :] == ["--local-cache", "a b"]
    assert (CU130 in server) is cuda13


@pytest.mark.parametrize(("args", "code"), [(["--help"], 0), (["--unknown"], 2)])
def test_the_script_installs_nothing_when_no_server_can_start(tmp_path: Path, args: list[str], code: int) -> None:
    result = _serve(tmp_path, args, {})

    assert result.returncode == code
    assert ("Start the SIE inference server" in result.stdout) is (code == 0)
    assert not (tmp_path / "resolve").exists()
    assert not (tmp_path / "server").exists()
