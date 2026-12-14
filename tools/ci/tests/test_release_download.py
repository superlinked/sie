from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

from tools.ci import release_artifact as artifact

ROOT = Path(__file__).resolve().parents[3]
ACTION = ROOT / ".github/actions/download-release-artifact/action.yml"
IDENTITY = {"version": "0.7.4", "tag_name": "v0.7.4", "source_revision": "a" * 40, "run_id": "1234"}


def action_steps() -> list[dict]:
    return yaml.safe_load(ACTION.read_text())["runs"]["steps"]


def run_step(step: dict, directory: Path) -> subprocess.CompletedProcess[str]:
    values = {
        "EVIDENCE": "",
        "DIRECTORY": str(directory),
        "KIND": "docker",
        "VERSION": IDENTITY["version"],
        "SHA": IDENTITY["source_revision"],
    }
    assert set(step["env"]) <= set(values)
    return subprocess.run(  # noqa: S603 - execute the checked-in action script
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],  # noqa: S607
        cwd=ROOT,
        env={**os.environ, **values, "GITHUB_RUN_ID": IDENTITY["run_id"]},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("missing", [None, "provenance.json", "image.tar", "truncated", "everything"])
def test_download_check_rejects_missing_files_and_clears_them(tmp_path, missing):
    directory = tmp_path / "artifact"
    if missing != "everything":
        directory.mkdir()
        (directory / "image.tar").write_bytes(b"tested image")
        artifact.create_manifest(directory, kind="docker", **IDENTITY)
        if missing == "truncated":
            (directory / "image.tar").write_bytes(b"tested")
        elif missing:
            (directory / missing).unlink()
    _, check, remove, _ = action_steps()
    result = run_step(check, directory)
    assert (result.returncode == 0) is (missing is None), result.stderr
    if missing in ("provenance.json", "everything"):
        assert "artifact is incomplete" in result.stderr
    if missing is not None:
        assert run_step(remove, directory).returncode == 0
        assert not directory.exists()


def test_failed_check_downloads_the_same_artifact_once_more():
    first, check, remove, second = action_steps()
    assert first["uses"] == second["uses"]
    assert first["with"] == second["with"]
    assert first["continue-on-error"] is check["continue-on-error"] is True
    assert remove["if"] == second["if"] == "steps.check.outcome == 'failure'"
    assert "continue-on-error" not in second


def test_release_workflows_download_only_through_the_checked_action():
    callers = set()
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        if not path.name.startswith(("release", "publish-")):
            continue
        for name, job in yaml.safe_load(path.read_text())["jobs"].items():
            for step in job.get("steps", []):
                uses = step.get("uses", "")
                assert not uses.startswith("actions/download-artifact@"), f"{path.name}: {name}"
                if uses == "./.github/actions/download-release-artifact":
                    assert len({"name", "pattern"} & step["with"].keys()) == 1
                    callers.add((path.name, name))
    assert callers == {
        ("publish-audio.yml", "publish"),
        ("publish-docker.yml", "push-server"),
        ("publish-docker.yml", "push-service"),
        ("publish-docker.yml", "push-index"),
        ("publish-docker.yml", "verify"),
        ("publish-docker.yml", "alias"),
        ("publish-helm.yml", "publish"),
        ("publish-native.yml", "publish"),
        ("release-native.yml", "build"),
        ("release.yml", "python-publish"),
        ("release.yml", "npm-publish"),
    }
