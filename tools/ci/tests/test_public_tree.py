from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from tools.ci import check_public_tree

REPOSITORY_ROOT = check_public_tree.REPOSITORY_ROOT


def test_reference_guard_reports_forbidden_text(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(check_public_tree, "REPOSITORY_ROOT", tmp_path)
    clean = tmp_path / "clean.txt"
    clean.write_text("https://github.com/superlinked/sie\n", encoding="utf-8")
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"packages/" + b"sie_cloud" + b"/gateway\n")
    findings = check_public_tree.violations([clean, bad])
    assert len(findings) == 1
    assert "forbidden public-tree reference" in findings[0]


def test_exported_tree_fallback_excludes_repository_metadata_and_generated_dependencies(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(check_public_tree, "REPOSITORY_ROOT", tmp_path)
    failed_git = subprocess.CompletedProcess([], 1)
    monkeypatch.setattr(check_public_tree.subprocess, "run", lambda *_args, **_kwargs: failed_git)
    source = tmp_path / "source.py"
    source.write_text("public\n")
    generated = tmp_path / "node_modules/dependency.txt"
    generated.parent.mkdir()
    generated.write_bytes(b"packages/" + b"sie_cloud" + b"/gateway\n")
    metadata = tmp_path / ".git/config"
    metadata.parent.mkdir()
    metadata.write_bytes(b"packages/" + b"sie_cloud" + b"/gateway\n")
    assert check_public_tree.candidate_paths() == [source]


@pytest.mark.parametrize(
    ("name", "allowed"),
    [
        *(
            (name, False)
            for name in (
                "tools/__init__.py",
                "tools/__init__.cpython-312-x86_64-linux-gnu.so",
                "argparse.py",
                "argparse.so",
                "json/__init__.py",
                ".mise.toml",
                ".miserc.toml",
                "mise.local.toml",
                "mise.ci.toml",
                ".mise/config.toml",
                "mise/config.toml",
                "mise-tasks/docker",
                ".config/mise.toml",
                ".config/mise/config.toml",
                ".tool-versions",
                ".npmrc",
                ".github/workflows/.x.yml",
                ".github/.tmp/.actions/x/action.yml",
                "tools/ci/.x/y.py",
                "tools/mise_tasks/common/.x",
            )
        ),
        *(
            (name, True)
            for name in (
                "mise.toml",
                ".gitignore",
                ".github/workflows/ci.yml",
                "integrations/__init__.py",
                "tools/ci/release_guard.py",
                "tools/benchmarks/stream_decode/__init__.py",
                "tools/benchmarks/cross_encoder_lora/.gitignore",
                "examples/x/.npmrc",
            )
        ),
    ],
)
def test_tree_refuses_files_that_tools_load_by_name(tmp_path: Path, monkeypatch, name: str, allowed: bool) -> None:
    monkeypatch.setattr(check_public_tree, "REPOSITORY_ROOT", tmp_path)
    assert (check_public_tree.ambient_files([tmp_path / name]) == []) is allowed


def test_tree_refuses_a_linked_package(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(check_public_tree, "REPOSITORY_ROOT", tmp_path)
    (tmp_path / "packages/x").mkdir(parents=True)
    (tmp_path / "json").symlink_to("packages/x")
    assert check_public_tree.ambient_files([tmp_path / "json"])


def test_bootstrap_uses_root_locks_even_in_ci() -> None:
    full_sync = (REPOSITORY_ROOT / "tools/mise_tasks/full-sync.bash").read_text()
    init = (REPOSITORY_ROOT / "tools/init.sh").read_text()
    package = (REPOSITORY_ROOT / "package.json").read_text()
    mise_config = (REPOSITORY_ROOT / "mise.toml").read_text()
    assert "mise run full-sync" in init
    assert "mise run sync" in full_sync
    assert "pnpm install --frozen-lockfile" in full_sync
    assert "packages/sie_ts_sdk" not in full_sync
    assert "CI:-" not in full_sync
    assert '"packageManager": "pnpm@9.15.9"' in package
    assert '"prepare": "pnpm run build"' in (REPOSITORY_ROOT / "packages/sie_ts_sdk/package.json").read_text()
    assert "MISE_" not in mise_config
    assert "XDG_CONFIG_HOME" not in mise_config
    assert "XDG_STATE_HOME" not in mise_config
    assert not (REPOSITORY_ROOT / ".npmrc").exists()
    assert not (REPOSITORY_ROOT / "packages/sie_ts_sdk/pnpm-lock.yaml").exists()


def test_root_workspace_uses_the_mise_uv_resolver() -> None:
    mise_config = tomllib.loads((REPOSITORY_ROOT / "mise.toml").read_text())
    manifest = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text())
    lock = tomllib.loads((REPOSITORY_ROOT / "uv.lock").read_text())
    uv_versions = mise_config["tools"]["uv"]
    # mise puts the first listed version on PATH; later entries serve other tasks.
    uv_version = uv_versions[0] if isinstance(uv_versions, list) else uv_versions
    assert f"uv=={uv_version}" in manifest["dependency-groups"]["dev"]
    locked_uv = [package for package in lock["package"] if package["name"] == "uv"]
    assert len(locked_uv) == 1
    assert locked_uv[0]["version"] == uv_version


def test_bootstrap_installs_canonical_rust_components() -> None:
    mise_config = tomllib.loads((REPOSITORY_ROOT / "mise.toml").read_text())
    assert mise_config["tools"]["rust"]["components"] == ["rustfmt", "clippy", "llvm-tools"]


def test_ci_is_fork_safe_and_actions_are_immutable() -> None:
    workflow = (REPOSITORY_ROOT / ".github/workflows/ci.yml").read_text()
    assert "pull_request_target" not in workflow
    assert "secrets." not in workflow
    assert "self-hosted" not in workflow
    assert "permissions:\n  contents: read" in workflow
    for name in (
        "CI / Policy",
        "CI / Python",
        "CI / TypeScript",
        "CI / Rust checks",
        "CI / Rust tests",
        "CI / Contracts",
        "CI / Helm",
        "CI / Required",
    ):
        assert f"name: {name}" in workflow
    action_lines = [line.strip() for line in workflow.splitlines() if "uses:" in line]
    assert action_lines
    assert all(
        "uses: ./.github/workflows/" in line or re.search(r"@[0-9a-f]{40}(?:\s|$)", line) for line in action_lines
    )


def test_ci_rust_job_owns_the_standalone_candle_workspace() -> None:
    workflow = (REPOSITORY_ROOT / ".github/workflows/ci.yml").read_text()
    manifest = "--manifest-path packages/sie_server_rust/Cargo.toml"
    assert f"cargo fmt {manifest} -- --check" in workflow
    assert f"cargo check {manifest} --locked --all-targets" in workflow
    assert f"cargo clippy {manifest} --locked --all-targets -- -D warnings" in workflow
    assert "python tools/ci/rust_tests.py" in workflow
