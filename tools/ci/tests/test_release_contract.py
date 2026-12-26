from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import tomllib
from copy import deepcopy
from pathlib import Path

import pytest

from tools.ci import check_release_contract as contract
from tools.ci import release_openapi


def run_audio_uploader(
    tmp_path: Path, *, asset_mode: str, remote_sha: str
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    tmp_path.mkdir()
    filename = "sie_audio_prep-0.7.4-cp312-abi3-manylinux_2_28_x86_64.whl"
    wheel = tmp_path / filename
    wheel.write_bytes(b"validated native wheel bytes")
    marker = tmp_path / "uploaded"
    calls = tmp_path / "calls"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    gh = fake_bin / "gh"
    gh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
emit_asset() {
  printf '{"assets":[{"id":1,"name":"%s","size":%s,"digest":"sha256:%s","browser_download_url":"%s"}]}\\n' \\
    "$AUDIO_WHEEL_FILENAME" "$FAKE_REMOTE_SIZE" "$FAKE_REMOTE_SHA" "$FAKE_BROWSER_URL"
}
if [[ "$1" == api && "$2" == repos/*/releases/tags/* ]]; then
  if [[ "$FAKE_ASSET_MODE" == missing && ! -f "$FAKE_UPLOAD_MARKER" ]]; then
    printf '{"assets":[]}\\n'
  else
    emit_asset
  fi
elif [[ "$1" == release && "$2" == upload ]]; then
  printf '%s\\n' "$*" >> "$FAKE_CALLS"
  touch "$FAKE_UPLOAD_MARKER"
else
  printf 'unexpected fake gh arguments: %s\\n' "$*" >&2
  exit 2
fi
"""
    )
    gh.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "AUDIO_WHEEL_FILENAME": filename,
        "GITHUB_REPOSITORY": "superlinked/sie",
        "RELEASE_TAG": "v0.7.4",
        "GH_TOKEN": str(tmp_path),
        "FAKE_ASSET_MODE": asset_mode,
        "FAKE_REMOTE_SIZE": str(wheel.stat().st_size),
        "FAKE_REMOTE_SHA": remote_sha,
        "FAKE_BROWSER_URL": f"https://github.com/superlinked/sie/releases/download/v0.7.4/{filename}",
        "FAKE_UPLOAD_MARKER": str(marker),
        "FAKE_CALLS": str(calls),
    }
    result = subprocess.run(  # noqa: S603
        ["/bin/bash", str(contract.ROOT / "tools/ci/upload_audio_prep_release_asset.bash"), str(wheel)],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    return result, marker, calls


def test_exact_package_matrices() -> None:
    assert contract.python_matrices() == (
        contract.PYTHON_DISTRIBUTIONS,
        contract.PYTHON_DISTRIBUTIONS,
    )
    assert contract.npm_matrix() == contract.NPM_PACKAGES


def test_release_please_surface_is_exact() -> None:
    assert contract.release_config_errors() == []


def test_release_please_bootstrap_is_the_exact_public_v073_commit() -> None:
    config = contract.load_json("release-please-config.json")
    assert config["bootstrap-sha"] == contract.RELEASE_BOOTSTRAP_SHA
    assert config["bootstrap-sha"] == "60996d9c30168e0f8e85b680295f147fdee87f61"
    assert "bootstrap-sha" not in config["packages"]["."]


@pytest.mark.parametrize("bootstrap_sha", [None, "60996d9", "b" * 40])
def test_release_please_rejects_any_other_bootstrap_boundary(monkeypatch, bootstrap_sha) -> None:
    real_load_json = contract.load_json

    def load_json(path):
        document = real_load_json(path)
        if path == "release-please-config.json":
            document = deepcopy(document)
            if bootstrap_sha is None:
                document.pop("bootstrap-sha")
            else:
                document["bootstrap-sha"] = bootstrap_sha
        return document

    monkeypatch.setattr(contract, "load_json", load_json)
    assert "release-please bootstrap-sha must be the exact public v0.7.3 commit" in contract.release_config_errors()


def openapi_surfaces() -> tuple[str, set[str]]:
    contracts = contract.workflow_job_blocks(".github/workflows/ci.yml")["contracts"]
    return contracts, set(release_openapi.OPENAPI_VERSION_SOURCES)


@pytest.mark.parametrize("document", sorted(contract.OPENAPI_VERSION_PATHS))
def test_release_pr_stamps_every_openapi_version_ci_regenerates(document) -> None:
    contracts, stamped = openapi_surfaces()
    assert contract.release_openapi_errors(contracts, stamped) == []
    assert contract.release_openapi_errors(contracts, stamped - {document})
    assert contract.release_openapi_errors(contracts.replace(document, ""), stamped)
    assert document in contract.RELEASE_LOCKS_STEP
    assert f"':!{document}'" in contract.RELEASE_PR_UPDATE_STEP


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("- run: mise run openapi\n", "# - run: mise run openapi\n"),
        ("- run: mise run openapi\n", "- run: echo mise run openapi\n"),
        ("- run: mise run openapi\n", "- run: mise run openapi\n        if: false\n"),
        ("packages/sie_gateway/openapi.json\n", "packages/sie_gateway/openapi.json\n          || true\n"),
        (
            "packages/sie_gateway/openapi.json\n",
            "packages/sie_gateway/openapi.json\n        continue-on-error: true\n",
        ),
        ("    timeout-minutes: 25\n", "    timeout-minutes: 25\n    continue-on-error: true\n"),
    ],
    ids=[
        "commented-regeneration",
        "echoed-regeneration",
        "skipped-regeneration",
        "diff-or-true",
        "diff-continue-on-error",
        "contracts-job-continue-on-error",
    ],
)
def test_release_openapi_contract_rejects_inactive_or_suppressed_commands(old, new) -> None:
    contracts, stamped = openapi_surfaces()
    assert contracts.count(old) == 1
    assert contract.release_openapi_errors(contracts.replace(old, new), stamped)


@pytest.mark.parametrize(
    ("job", "old", "new"),
    [
        ("release-locks", " --ignore-scripts", ""),
        ("release-locks", "--frozen-lockfile", "--no-frozen-lockfile"),
        ("release-locks", "python -I tools", "python tools"),
        ("release-locks", "set -euo pipefail", "set +e"),
        ("release-locks", "      - id: refresh\n", "      - id: refresh\n        continue-on-error: true\n"),
        ("release-locks", "persist-credentials: false", "persist-credentials: true"),
        ("release-locks", "    outputs:\n      patch: ${{ steps.refresh.outputs.patch }}\n", ""),
        ("release-locks", "steps.refresh.outputs.patch", "steps.refresh.outputs.other"),
        ("release-locks", "    if: needs.release-please.outputs.release_pr_base != ''\n", "    if: false\n"),
        (
            "release-locks",
            "    timeout-minutes: 30\n",
            "    timeout-minutes: 30\n    environment: release-automation\n",
        ),
        ("release-locks", "contents: read", "contents: write"),
        (
            "release-locks",
            "        run: |\n",
            "        env:\n          GH_TOKEN: ${{ github.token }}\n        run: |\n",
        ),
        ("release-pr-update", "    environment: release-automation\n", ""),
        ("release-pr-update", "contents: read", "contents: write"),
        ("release-pr-update", " ':!Cargo.lock'", " ':!Cargo.lock' ':!.github'"),
        ("release-pr-update", '            test -z "$(git diff --cached --summary)"\n', ""),
        ("release-pr-update", '--force-with-lease="refs/heads/$branch:$BASE_SHA"', "--force"),
        ("release-pr-update", "    steps:\n", "    steps:\n      - run: mise exec -- uv lock --project .\n"),
        ("release-pr-update", "    steps:\n", "    steps:\n      - run: python3 tools/ci/release_openapi.py\n"),
        ("release-please", "    steps:\n", "    steps:\n      - run: mise exec -- uv lock --project .\n"),
    ],
)
def test_dependency_tools_and_the_app_token_stay_in_separate_jobs(job, old, new) -> None:
    blocks = contract.workflow_job_blocks(".github/workflows/release.yml")
    assert contract.release_refresh_errors(blocks) == []
    assert old in blocks[job]
    assert contract.release_refresh_errors({**blocks, job: blocks[job].replace(old, new)})


SDK_MANIFEST = "packages/sie_ts_sdk/package.json"
UV_LOCK = """\
[[package]]
name = "other"
version = "0.11.70"
wheels = [{ url = "https://example.invalid/other.whl", hash = "sha256:aa" }]

[[package]]
name = "same-version"
version = "0.11.7"

[[package]]
name = "sie-placement"
version = "0.11.7"

[[package]]
name = "sie-sdk"
version = "0.11.7"
"""
CARGO_LOCK = '[[package]]\nname = "sie-gateway"\nversion = "0.11.7"\n\n[[package]]\nname = "x"\nversion = "0.11.0"\n'
PNPM_LOCK = "lockfileVersion: '9.0'\nversion: 0.11.7\n"
OPENAPI = '{\n  "info": {\n    "title": "SIE",\n    "version": "0.11.7"\n  }\n}\n'
# release-please already wrote the new version here; the refresh restores the layout.
SDK = '{\n  "version": "0.11.8",\n  "files": [\n    "dist"\n  ],\n  "scripts": {"test": "vitest run !x"}\n}\n'
RELEASE_FILES = {
    "uv.lock": UV_LOCK,
    "pnpm-lock.yaml": PNPM_LOCK,
    "Cargo.lock": CARGO_LOCK,
    SDK_MANIFEST: SDK,
    "packages/sie_server/openapi.json": OPENAPI,
    "packages/sie_gateway/openapi.json": OPENAPI,
}
REFRESHED = {
    name: re.sub(r'((?:name = "sie-(?:sdk|gateway)"\nversion =|"version":) )"0.11.7"', r'\1"0.11.8"', text).replace(
        '[\n    "dist"\n  ]', '["dist"]'
    )
    for name, text in RELEASE_FILES.items()
}


def run_release_pr_update(tmp_path, change, *, moved=False, remote_fault=""):
    """Run the real push step on a refresh patch and return its result, output and pushed files."""
    branch = "release-please--branches--main"
    remote, work, runner = tmp_path / "remote.git", tmp_path / "work", tmp_path / "runner"
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

    def git(*args, cwd=work):
        command = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args]
        return subprocess.run(command, cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout  # noqa: S603

    work.mkdir()
    runner.mkdir()
    git("init", "-q", "-b", branch)
    for name, text in {**RELEASE_FILES, "README.md": "read me\n"}.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text(text)
    for version in ("0.11.7", "0.11.8"):
        (work / ".release-please-manifest.json").write_text(json.dumps({".": version}))
        git("add", ".")
        git("commit", "-qm", f"chore(main): release {version}")
    git("clone", "-q", "--bare", str(work), str(remote), cwd=tmp_path)
    git("remote", "add", "origin", str(remote))
    base = git("rev-parse", "HEAD").strip()

    change(work)
    git("add", ".")
    patch = git("diff", "--cached", "--binary")
    git("reset", "-q", "--hard")
    if moved:
        git("commit", "-q", "--allow-empty", "-m", "newer")
        git("push", "-q", "origin", branch)
        git("reset", "-q", "--hard", base)
    before = git("rev-parse", branch, cwd=remote).strip()

    output = tmp_path / "output"
    output.touch()
    script = textwrap.dedent(contract.RELEASE_PR_UPDATE_STEP.partition("run: |\n")[2])
    command = ["bash", "-c", f"{remote_fault}\n{script}"]
    result = subprocess.run(  # noqa: S603
        command,
        cwd=work,
        env={
            **env,
            "BASE_SHA": base,
            "PATCH": base64.b64encode(gzip.compress(patch.encode())).decode(),
            "RUNNER_TEMP": str(runner),
            "GITHUB_OUTPUT": str(output),
            "REMOTE": str(remote),
        },
        check=False,
        capture_output=True,
        text=True,
    )
    after = git("for-each-ref", "--format=%(objectname)", f"refs/heads/{branch}", cwd=remote).strip()
    if not after:
        return result, bool(output.read_text()), None
    if output.read_text():
        assert output.read_text() == f"sha={after}\n"
    return result, bool(output.read_text()), set(git("diff", "--name-only", before, after, cwd=remote).split())


def write_refreshed(work):
    for name, text in REFRESHED.items():
        (work / name).write_text(text)


def test_release_pr_update_skips_exactly_the_packages_with_their_own_version():
    config = json.loads((contract.ROOT / "release-please-config.json").read_text())
    released = set()
    for entry in config["packages"]["."]["extra-files"]:
        if entry["path"].endswith(".toml"):
            manifest = tomllib.loads((contract.ROOT / entry["path"]).read_text())
            released.add((manifest.get("project") or manifest["package"])["name"])
    locked = {
        package["name"]
        for lock in ("uv.lock", "Cargo.lock")
        for package in tomllib.loads((contract.ROOT / lock).read_text())["package"]
        if package["name"].startswith("sie-")
    }
    assert f"sie-({'|'.join(sorted(name[4:] for name in locked - released))})" in contract.RELEASE_PR_UPDATE_STEP


def test_release_pr_update_pushes_a_refreshed_version(tmp_path):
    result, reported, pushed = run_release_pr_update(tmp_path, write_refreshed)
    assert result.returncode == 0, result.stderr
    assert reported
    assert pushed == set(RELEASE_FILES) - {"pnpm-lock.yaml"}


@pytest.mark.parametrize("moved", [False, True])
def test_release_pr_update_leaves_a_current_or_moved_release_pr_unchanged(tmp_path, moved):
    change = write_refreshed if moved else lambda work: None
    result, reported, pushed = run_release_pr_update(tmp_path, change, moved=moved)
    assert result.returncode == 0, result.stderr
    assert reported is not moved
    assert pushed == set()


@pytest.mark.parametrize(
    ("old", "new"),
    [(r"\Z", '\0{"scripts": {"postinstall": "node x.js"}}\n'), ("!", "\0"), (r"\Z", "\0")],
    ids=["hidden-text", "in-a-string", "at-the-end"],
)
def test_release_pr_update_refuses_a_nul_byte(tmp_path, old, new):
    def change(work):
        write_refreshed(work)
        path = work / SDK_MANIFEST
        text, count = re.subn(old, lambda _: new, path.read_text())
        assert count == 1
        path.write_text(text)

    result, reported, pushed = run_release_pr_update(tmp_path, change)
    assert result.returncode != 0
    assert "jq" not in result.stderr
    assert "must change in exactly" not in result.stdout
    assert not reported
    assert pushed == set()


def test_release_pr_update_fails_when_it_cannot_read_the_branch(tmp_path):
    fault = 'git() { [ "$1" != ls-remote ] && command git "$@"; }'
    result, reported, pushed = run_release_pr_update(tmp_path, write_refreshed, remote_fault=fault)
    assert result.returncode != 0
    assert "has changed" not in result.stdout
    assert not reported
    assert pushed == set()


@pytest.mark.parametrize("deleted", [False, True])
def test_release_pr_update_never_recreates_or_overwrites_the_branch(tmp_path, deleted):
    ref = "refs/heads/release-please--branches--main"
    change = f"-d {ref}" if deleted else f"{ref} {ref}^"
    fault = f'git() {{ [ "$1" = push ] && command git -C "$REMOTE" update-ref {change}; command git "$@"; }}'
    result, reported, pushed = run_release_pr_update(tmp_path, write_refreshed, remote_fault=fault)
    assert result.returncode != 0
    assert "stale info" in result.stderr
    assert not reported
    assert pushed == (None if deleted else {".release-please-manifest.json"})


@pytest.mark.parametrize("case", ["other-file", "new-file", "deleted", "symlink", "mode"])
def test_release_pr_update_refuses_other_files_and_file_types(tmp_path, case):
    def change(work):
        write_refreshed(work)
        if case == "other-file":
            (work / "README.md").write_text("changed\n")
        elif case == "new-file":
            (work / "added").write_text("new\n")
        elif case == "mode":
            (work / "uv.lock").chmod(0o755)
        else:
            (work / "uv.lock").unlink()
        if case == "symlink":
            (work / "uv.lock").symlink_to("README.md")

    result, reported, pushed = run_release_pr_update(tmp_path, change)
    assert result.returncode != 0
    assert not reported
    assert pushed == set()


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("uv.lock", "https://example.invalid/other.whl", "https://example.invalid/replaced.whl"),
        ("uv.lock", "sha256:aa", "sha256:bb"),
        ("uv.lock", 'version = "0.11.70"', 'version = "0.11.71"'),
        ("uv.lock", 'version = "0.11.70"', 'version = "0.11.8"'),
        ("uv.lock", 'version = "0.11.8"\n', 'version = "0.11.8" # note\n'),
        ("uv.lock", 'version = "0.11.8"\n', 'version = "0.11.8"\nsource = { url = "https://example.invalid" }\n'),
        ("uv.lock", 'version = "0.11.8"\n', ""),
        ("uv.lock", '"same-version"\nversion = "0.11.7"', '"same-version"\nversion = "0.11.8"'),
        ("uv.lock", '"sie-placement"\nversion = "0.11.7"', '"sie-placement"\nversion = "0.11.8"'),
        ("uv.lock", 'version = "0.11.8"', 'version = "0.11.7"'),
        ("Cargo.lock", 'version = "0.11.0"', 'version = "0.11.8"'),
        ("packages/sie_server/openapi.json", '"version": "0.11.8"', '"version": "0.11.7"'),
        ("pnpm-lock.yaml", "version: 0.11.7", "version: 0.11.8"),
        ("packages/sie_server/openapi.json", '"title": "SIE"', '"title": "Other"'),
        ("packages/sie_gateway/openapi.json", '"version": "0.11.8"', '"version": "0.11.9"'),
        (SDK_MANIFEST, '"scripts": {', '"scripts": {"postinstall": "node x.js", '),
        (SDK_MANIFEST, "vitest run", "vitestrun"),
        (SDK_MANIFEST, '"version": "0.11.8"', '"version": "0.11.9"'),
        (SDK_MANIFEST, '"files"', '"scripts": {"postinstall": "node x.js"}, "files"'),
    ],
)
def test_release_pr_update_refuses_anything_but_the_release_version(tmp_path, name, old, new):
    def change(work):
        write_refreshed(work)
        assert REFRESHED[name].count(old) == 1
        (work / name).write_text(REFRESHED[name].replace(old, new))

    result, reported, pushed = run_release_pr_update(tmp_path, change)
    assert result.returncode != 0
    assert f"::error::{name} must change in exactly the release version" in result.stdout
    assert "ordinary PR" in result.stdout
    assert not reported
    assert pushed == set()


@pytest.mark.parametrize("document", sorted(contract.OPENAPI_VERSION_PATHS))
def test_release_please_must_not_rewrite_generated_openapi(monkeypatch, document) -> None:
    real_load_json = contract.load_json

    def load_json(path):
        loaded = real_load_json(path)
        if path == "release-please-config.json":
            loaded = deepcopy(loaded)
            extra_file = {"type": "json", "path": document, "jsonpath": "$.info.version"}
            loaded["packages"]["."]["extra-files"].append(extra_file)
        return loaded

    monkeypatch.setattr(contract, "load_json", load_json)
    monkeypatch.setattr(contract, "EXTRA_VERSION_PATHS", contract.EXTRA_VERSION_PATHS | {document})
    assert contract.release_config_errors() == [
        "generated OpenAPI documents must be stamped, not rewritten by release-please"
    ]


def test_option_ext_mpl_exception_is_exact_and_cannot_broaden() -> None:
    policy = tomllib.loads((contract.ROOT / "deny.toml").read_text())
    assert contract._license_policy_errors(policy) == []

    globally_allowed = deepcopy(policy)
    globally_allowed["licenses"]["allow"].append("MPL-2.0")
    assert "MPL-2.0 must not be globally allowed" in contract._license_policy_errors(globally_allowed)

    wildcard_version = deepcopy(policy)
    option_ext = next(entry for entry in wildcard_version["licenses"]["exceptions"] if entry["name"] == "option-ext")
    option_ext["version"] = "*"
    assert "option-ext MPL-2.0 allowance must be confined to exact version 0.2.0" in contract._license_policy_errors(
        wildcard_version
    )

    extra_crate = deepcopy(policy)
    extra_crate["licenses"]["exceptions"].append({"name": "unreviewed", "allow": ["MPL-2.0"]})
    assert (
        "cargo-deny MPL-2.0 exception surface differs from the reviewed crate set"
        in contract._license_policy_errors(extra_crate)
    )


def test_release_workflows_are_pinned_and_fail_closed() -> None:
    assert contract.workflow_pin_errors() == []
    assert contract.release_workflow_errors() == []
    assert contract.publisher_job_errors() == []


@pytest.mark.parametrize(
    "retention",
    [
        "5",
        "5 # too short for release recovery",
        "29",
        "${{ github.event_name == 'release' && 5 || 30 }}",
        "${{ github.event_name == 'release' && 29 || 5 }}",
        "${{ github.event_name == 'workflow_dispatch' && 30 || 5 }}",
        "${{ inputs.retention_days }}",
    ],
)
def test_artifact_retention_rejects_short_or_unverified_release_recovery(retention):
    assert contract.artifact_retention_errors("release-docker.yml", f"          retention-days: {retention}\n")


@pytest.mark.parametrize(
    "retention",
    [
        "30",
        "30 # retain release recovery artifacts",
        "90",
        "${{ github.event_name == 'release' && 30 || 5 }}",
        "${{ github.event_name == 'release' && 30 || 5 }} # shorter rehearsals",
    ],
)
def test_artifact_retention_allows_full_release_recovery(retention):
    assert contract.artifact_retention_errors("release-docker.yml", f"          retention-days: {retention}\n") == []


@pytest.mark.parametrize("replacement", ["  queue: single", "  queue: arbitrary", "", "  queue: max\n  queue: single"])
def test_release_queue_must_retain_pending_runs(replacement):
    top = (contract.ROOT / ".github/workflows/release.yml").read_text()
    ci = (contract.ROOT / ".github/workflows/ci.yml").read_text()
    assert contract.release_queue_errors(top, ci) == []
    assert contract.release_queue_errors(top.replace("  queue: max", replacement), ci)


def test_release_queue_cancellation_and_linter_exception_are_exact():
    top = (contract.ROOT / ".github/workflows/release.yml").read_text()
    ci = (contract.ROOT / ".github/workflows/ci.yml").read_text()
    assert contract.release_queue_errors(top.replace("cancel-in-progress: false", "cancel-in-progress: true"), ci)
    assert contract.release_queue_errors(top, ci.replace(contract.QUEUE_SCHEMA_DIAGNOSTIC, ".*"))
    diagnostic = 'unexpected key "queue" for "concurrency" section. expected one of "cancel-in-progress", "group"'
    assert re.fullmatch(contract.QUEUE_SCHEMA_DIAGNOSTIC, diagnostic)
    assert not re.fullmatch(contract.QUEUE_SCHEMA_DIAGNOSTIC, diagnostic.replace('"queue"', '"bogus"'))


@pytest.mark.parametrize(
    "group",
    [
        "public-release-main",
        "${{ github.event_name == 'push' && 'public-release-push' || 'public-release-main' }}",
        "${{ github.event_name == 'release' && format('run-{0}', github.run_id) || 'public-release-main' }}",
    ],
)
def test_push_runs_cannot_hold_the_publication_queue(group):
    top = (contract.ROOT / ".github/workflows/release.yml").read_text()
    ci = (contract.ROOT / ".github/workflows/ci.yml").read_text()
    assert contract.RELEASE_QUEUE_GROUP in top
    assert contract.release_queue_errors(top.replace(contract.RELEASE_QUEUE_GROUP, group), ci)


@pytest.mark.parametrize(
    "replacement",
    [
        "",
        contract.RELEASE_AUTHORING_CONCURRENCY.replace("public-release-authoring", "public-release-main"),
        "    concurrency:\n      group: public-release-authoring\n      cancel-in-progress: false\n",
        "    concurrency:\n      group: public-release-authoring\n      cancel-in-progress: true\n",
        "    concurrency:\n      group: public-release-authoring\n      queue: max\n",
        contract.RELEASE_AUTHORING_CONCURRENCY + "      queue: max\n",
    ],
)
def test_newest_push_must_replace_the_authoring_job(replacement):
    blocks = contract.workflow_job_blocks(".github/workflows/release.yml")
    assert contract.release_authoring_concurrency_errors(blocks) == []
    assert contract.RELEASE_AUTHORING_CONCURRENCY in blocks["release-please"]
    authoring = blocks["release-please"].replace(contract.RELEASE_AUTHORING_CONCURRENCY, replacement)
    assert contract.release_authoring_concurrency_errors({**blocks, "release-please": authoring})


@pytest.mark.parametrize("job", ["prepare", "python-publish", "docker", "complete", "recover"])
def test_only_authoring_may_use_job_level_concurrency(job):
    blocks = contract.workflow_job_blocks(".github/workflows/release.yml")
    changed = blocks[job] + "\n    concurrency:\n      group: public-release-authoring\n"
    assert contract.release_authoring_concurrency_errors({**blocks, job: changed})


def test_authoring_must_check_freshness_before_any_other_step():
    blocks = contract.workflow_job_blocks(".github/workflows/release.yml")
    authoring = blocks["release-please"]
    step = contract.RELEASE_AUTHORING_FRESHNESS_STEP
    assert step in authoring
    removed = authoring.replace(step, "")
    moved = removed + "\n" + step
    assert contract.release_authoring_concurrency_errors({**blocks, "release-please": removed})
    assert contract.release_authoring_concurrency_errors({**blocks, "release-please": moved})


def test_authoring_freshness_step_refuses_a_push_behind_main(tmp_path):
    work = tmp_path / "work"
    remote = tmp_path / "owner" / "repo.git"
    git_env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

    def git(*args, cwd=work):
        command = ["git", *args]
        result = subprocess.run(command, cwd=cwd, env=git_env, check=True, capture_output=True, text=True)  # noqa: S603
        return result.stdout.strip()

    work.mkdir()
    git("init", "-q", "-b", "main")
    identity = ("-c", "user.name=test", "-c", "user.email=test@example.invalid")
    git(*identity, "commit", "-q", "--allow-empty", "-m", "older")
    older = git("rev-parse", "HEAD")
    git(*identity, "commit", "-q", "--allow-empty", "-m", "newer")
    newer = git("rev-parse", "HEAD")
    git("clone", "-q", "--bare", str(work), str(remote))
    script = textwrap.dedent(contract.RELEASE_AUTHORING_FRESHNESS_STEP.partition("run: |\n")[2])

    def run_step(sha):
        env = {**git_env, "GITHUB_SERVER_URL": tmp_path.as_uri(), "GITHUB_REPOSITORY": "owner/repo", "GITHUB_SHA": sha}
        command = ["bash", "-c", script]
        return subprocess.run(command, cwd=tmp_path, env=env, check=False, capture_output=True, text=True)  # noqa: S603

    assert run_step(newer).returncode == 0
    stale = run_step(older)
    assert stale.returncode == 1
    assert f"::error::{older} is behind main ({newer})" in stale.stdout
    git("update-ref", "-d", "refs/heads/main", cwd=remote)
    assert run_step(newer).returncode != 0


def run_workflow_step(tmp_path, step, *, gh_reply, gh_status=0):
    """Run a workflow step with a fake git remote and a gh that returns one reply."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    main_sha = "b" * 40
    (fake_bin / "git").write_text(f"#!/usr/bin/env bash\nprintf '{main_sha}\\trefs/heads/main\\n'\n")
    (fake_bin / "gh").write_text(
        "#!/usr/bin/env bash\n"
        'printf "%s\\n" "$*" > "$GH_CALL"\n'
        '[ "$GH_STATUS" = 0 ] && printf "%s\\n" "$GH_REPLY"\n'
        'exit "$GH_STATUS"\n'
    )
    for tool in fake_bin.iterdir():
        tool.chmod(0o755)
    output = tmp_path / "output"
    output.touch()
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "GH_CALL": str(tmp_path / "call"),
        "GH_REPLY": gh_reply,
        "GH_STATUS": str(gh_status),
        "GITHUB_OUTPUT": str(output),
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_SERVER_URL": "https://example.invalid",
        "GITHUB_SHA": "a" * 40,
    }
    script = textwrap.dedent(step.partition("run: |\n")[2])
    command = ["bash", "-c", script]
    result = subprocess.run(command, env=env, check=False, capture_output=True, text=True)  # noqa: S603
    return result, (tmp_path / "call").read_text(), output.read_text()


@pytest.mark.parametrize(
    ("status", "gh_status", "accepted"),
    [
        ("identical", 0, True),
        ("behind", 0, True),
        ("ahead", 0, False),
        ("diverged", 0, False),
        ("", 0, False),
        ("behind", 1, False),
    ],
)
def test_prepare_accepts_only_a_commit_on_main(tmp_path, status, gh_status, accepted):
    step = contract.RELEASE_MAIN_ANCESTRY_STEP
    result, call, _ = run_workflow_step(tmp_path, step, gh_reply=status, gh_status=gh_status)
    assert (result.returncode == 0) is accepted
    assert f"repos/owner/repo/compare/{'b' * 40}...{'a' * 40}" in call


def test_prepare_checks_main_before_running_code_from_the_tag(monkeypatch):
    original = contract.workflow_job_blocks
    step = contract.RELEASE_MAIN_ANCESTRY_STEP

    def errors_with(change):
        def blocks(path):
            jobs = original(path)
            return {**jobs, "prepare": change(jobs["prepare"])} if path.endswith("/release.yml") else jobs

        monkeypatch.setattr(contract, "workflow_job_blocks", blocks)
        return contract.release_workflow_errors()

    assert errors_with(lambda block: block) == []
    assert errors_with(lambda block: block.replace(step, ""))
    assert errors_with(lambda block: block.replace(step, "") + "\n" + step)


RELEASE = ".github/workflows/release.yml"
PUBLISH_DOCKER = ".github/workflows/publish-docker.yml"
UPDATE_STEPS = contract.RELEASE_PR_UPDATE_JOB.partition("    steps:\n")[0] + "    steps:\n"
PUBLISH_HELM = ".github/workflows/publish-helm.yml"
CI = ".github/workflows/ci.yml"
DOWNLOAD = ".github/actions/download-release-artifact/action.yml"
TREE_STEP = "run: python3 tools/ci/check_public_tree.py\n"
CONTRACT_STEP = """\
run: >-
          mise exec --no-deps python uv github:rhysd/actionlint -- uv run --frozen --project .
          python tools/ci/check_release_contract.py
"""
RECOVER = "    permissions:\n      contents: read\n      actions: write\n"
PREPARE_GUARD = "        run: python3 tools/ci/release_guard.py prepare\n"
PUBLISH_GUARD = "      - name: Validate trusted publication context and tag binding\n"
PYPI_STEPS = re.split(
    r"(?m)^(?=      - )", contract.workflow_job_blocks(RELEASE)["python-publish"].partition("    steps:\n")[2]
)
PYPI_GUARD, PYPI_DOWNLOAD = PYPI_STEPS[2:4]
APP_KEY = "${{ secrets.PUBLIC_RELEASE_APP_PRIVATE_KEY }}"
PUBLISH_STEP = "      - name: Publish and verify the same chart bytes"


def new_job(body):
    return f"jobs:\n  extra:\n    runs-on: ubuntu-24.04\n{body}    steps:\n      - run: 'true'\n"


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        *(
            pytest.param(RELEASE, step, step + key, id=f"{name}-{key.split(':')[0].strip()}")
            for name, step in (
                ("main-check", contract.RELEASE_MAIN_ANCESTRY_STEP),
                ("freshness", contract.RELEASE_AUTHORING_FRESHNESS_STEP),
                ("hold", contract.RELEASE_PR_HOLD_STEP),
                ("prepare-guard", PREPARE_GUARD),
            )
            for key in ("        if: false\n", "        continue-on-error: true\n", "        shell: true {0}\n")
        ),
        pytest.param(PUBLISH_DOCKER, PUBLISH_GUARD, PUBLISH_GUARD + "        if: false\n", id="publish-guard-if"),
        pytest.param(
            RELEASE,
            f"{PYPI_GUARD}{PYPI_DOWNLOAD}",
            f"{PYPI_DOWNLOAD}{PYPI_GUARD}",
            id="publish-guard-later",
        ),
        pytest.param(
            RELEASE,
            f"{PYPI_GUARD}{PYPI_DOWNLOAD}",
            f"      - run: echo 'release_guard.py publish'\n{PYPI_DOWNLOAD}{PYPI_GUARD}",
            id="publish-guard-only-mentioned",
        ),
        pytest.param(RELEASE, "jobs:\n", "defaults:\n  run:\n    shell: true {0}\njobs:\n", id="default-shell"),
        pytest.param(RELEASE, "  prepare:\n", "  prepare:\n    continue-on-error: true\n", id="job-continue"),
        *(
            pytest.param(RELEASE, UPDATE_STEPS, UPDATE_STEPS + f"      - {step}\n", id=f"update-{step}")
            for step in ("run: bash ./packages/x.sh", "run: node packages/x.js", "uses: ./.github/actions/x")
        ),
        pytest.param(
            RELEASE,
            "          permission-pull-requests: write\n",
            "          permission-pull-requests: write\n          permission-workflows: write\n",
            id="app-token-workflows",
        ),
        pytest.param(
            RELEASE,
            "          permission-contents: write\n          permission-pull-requests: write\n",
            "",
            id="app-token-every-permission",
        ),
        pytest.param(
            RELEASE,
            "jobs:\n",
            new_job(f"    environment: release-automation\n    env:\n      KEY: {APP_KEY}\n"),
            id="new-app-job",
        ),
        pytest.param(RELEASE, "jobs:\n", new_job("    environment:\n      name: pypi\n"), id="new-environment-job"),
        pytest.param(
            RELEASE,
            "jobs:\n",
            new_job("    environment: pypi\n    permissions:\n      id-token: write\n"),
            id="new-pypi-job",
        ),
        pytest.param(
            ".github/workflows/ci.yml",
            "jobs:\n",
            new_job("    permissions: {id-token: write}\n"),
            id="other-workflow-id-token",
        ),
        pytest.param(".github/workflows/ci.yml", "jobs:\n", new_job("    permissions: write-all\n"), id="write-all"),
        pytest.param(
            ".github/workflows/ci.yml",
            "jobs:\n",
            new_job("    env:\n      KEY: ${{ toJSON(secrets) }}\n"),
            id="other-workflow-secrets",
        ),
        pytest.param(RELEASE, "permissions:\n  contents: read\n", "permissions: write-all\n", id="workflow-write"),
        pytest.param(RELEASE, "permissions:\n  contents: read\n", "", id="workflow-default-permissions"),
        pytest.param(CI, "permissions:\n  contents: read\n", "", id="ci-default-permissions"),
        pytest.param(RELEASE, "jobs:\n", "env:\n  BASH_ENV: x.sh\njobs:\n", id="workflow-env"),
        *(
            pytest.param(RELEASE, PYPI_DOWNLOAD, f"{PYPI_DOWNLOAD}      - run: {command}\n", id=f"publisher-{command}")
            for command in (
                "python3 -m tools.ci.release_artifact",
                "python3 -c 'import json'",
                "python3 packages/x.py",
                "test -f x && uv run x",
                "mise run docker",
                "mise exec -- helm version",
            )
        ),
        pytest.param(
            DOWNLOAD, "python3 tools/ci/release_artifact.py", "python3 -m tools.ci.release_artifact", id="action"
        ),
        pytest.param(
            RELEASE, "python3 tools/ci/release_recovery.py", "python3 -m tools.ci.release_recovery", id="recover"
        ),
        pytest.param(PUBLISH_HELM, "          MISE_NO_CONFIG: '1'\n", "          OTHER: '1'\n", id="mise-config"),
        pytest.param(PUBLISH_HELM, "          install: false\n", "", id="mise-install"),
        pytest.param(PUBLISH_HELM, "helm@3.16.4", "helm@3.16.3", id="helm-version"),
        *(
            pytest.param(CI, f"      - {step}", f"      - {key}\n        {step}", id=f"{name}-{key}")
            for name, step in (("tree", TREE_STEP), ("contract", CONTRACT_STEP))
            for key in ("if: false", "continue-on-error: true", "shell: true {0}")
        ),
        pytest.param(CI, f"      - {TREE_STEP}", "", id="tree-removed"),
        pytest.param(CI, f"      - {TREE_STEP}", f"      - run: 'true'\n      - {TREE_STEP}", id="tree-later"),
        pytest.param(CI, CONTRACT_STEP, CONTRACT_STEP.rstrip("\n") + " || true\n", id="contract-ignored"),
        *(
            pytest.param(CI, "  policy:\n", f"  policy:\n    {key}\n", id=f"policy-{key}")
            for key in ("if: false", "continue-on-error: true", "needs: bootstrap", "env: {BASH_ENV: x.sh}")
        ),
        pytest.param(CI, "jobs:\n", "defaults: {run: {shell: 'true {0}'}}\njobs:\n", id="ci-shell"),
        pytest.param(RELEASE, "jobs:\n", new_job("").replace("  extra:", '  "extra":'), id="unreadable-job"),
        pytest.param(RELEASE, RECOVER, RECOVER.replace("contents: read", "contents: write"), id="recover-contents"),
        pytest.param(RELEASE, RECOVER, "    environment: release-automation\n" + RECOVER, id="recover-environment"),
        pytest.param(RELEASE, "          cache: false\n", "", id="release-locks-cache"),
        pytest.param(
            ".github/workflows/publish-helm.yml",
            "          cache: false\n",
            "          cache: true\n",
            id="publish-cache",
        ),
        pytest.param(
            ".github/workflows/release-helm.yml",
            "          cache: ${{ github.event_name != 'release' }}\n",
            "",
            id="builder-cache",
        ),
        pytest.param(
            PUBLISH_DOCKER,
            '--image "$IMAGE"',
            "--image 'ghcr.io/superlinked/sie-server:${{ matrix.bundle }}'",
            id="publisher-matrix-in-shell",
        ),
        pytest.param(
            PUBLISH_DOCKER, '--image "$IMAGE"', "--image '${{ needs.matrix.outputs.server }}'", id="needs-in-shell"
        ),
        pytest.param(
            PUBLISH_DOCKER,
            "python3 tools/mise_tasks/docker_task.py matrix",
            "mise run docker -- matrix",
            id="docker-matrix-project",
        ),
        pytest.param(
            PUBLISH_DOCKER,
            "      github.sha == inputs.sha\n    runs-on: blacksmith-8vcpu-ubuntu-2404\n",
            "      github.sha == inputs.sha || true\n    runs-on: blacksmith-8vcpu-ubuntu-2404\n",
            id="publisher-condition-or",
        ),
        pytest.param(
            RELEASE,
            "      needs.artifacts-ready.result == 'success' &&\n      contains(",
            "      needs.artifacts-ready.result == 'success' && false == false &&\n      contains(",
            id="publisher-condition-extra",
        ),
        pytest.param(
            PUBLISH_HELM,
            "          ref: ${{ inputs.sha }}\n          persist-credentials: false\n",
            "          ref: main\n          persist-credentials: false\n",
            id="publisher-checkout-ref",
        ),
        pytest.param(
            PUBLISH_HELM,
            "          persist-credentials: false\n",
            "          persist-credentials: true\n",
            id="publisher-checkout-credentials",
        ),
        pytest.param(
            RELEASE,
            "      PUBLIC_RELEASE_PUBLISHING_ENABLED: ${{ vars.PUBLIC_RELEASE_PUBLISHING_ENABLED }}\n    steps:\n",
            "      PUBLIC_RELEASE_PUBLISHING_ENABLED: ${{ vars.PUBLIC_RELEASE_PUBLISHING_ENABLED }}\n"
            "      PYTHONPATH: .\n    steps:\n",
            id="publisher-job-env",
        ),
        pytest.param(
            RELEASE,
            "    timeout-minutes: 10\n    outputs:\n      sha:",
            "    timeout-minutes: 10\n    env:\n      BASH_ENV: x.sh\n    outputs:\n      sha:",
            id="prepare-env",
        ),
        pytest.param(
            RELEASE,
            "    runs-on: ubuntu-24.04\n    timeout-minutes: 10\n    outputs:\n      sha:",
            "    runs-on: self-hosted\n    timeout-minutes: 10\n    outputs:\n      sha:",
            id="prepare-runner",
        ),
        pytest.param(PUBLISH_HELM, "          sha256: ", "          # sha256: ", id="mise-checksum"),
        *(
            pytest.param(PUBLISH_HELM, PUBLISH_STEP, f"{extra}{PUBLISH_STEP}", id=f"publisher-{name}")
            for name, extra in (
                ("expression-env", "      - run: 'true'\n        env: ${{ fromJSON(inputs.version) }}\n"),
                ("path-env", "      - run: 'true'\n        env:\n          PATH: packages/bin\n"),
                ("github-env", '      - run: echo PYTHONPATH=packages >> "$GITHUB_ENV"\n'),
                ("github-path", '      - run: echo "$PWD/packages" >> "$GITHUB_PATH"\n'),
                ("shell", "      - run: 'true'\n        shell: bash --rcfile packages/x.sh -i {0}\n"),
                ("git", "      - run: git fetch --depth=1 origin main && git checkout FETCH_HEAD\n"),
                (
                    "upper-checkout",
                    "      - uses: Actions/checkout@93cb6efe18208431cddfb8368fd83d5badbf9bfd\n"
                    "        with:\n          ref: main\n",
                ),
                (
                    "upper-mise",
                    "      - uses: JDX/mise-action@c37c93293d6b742fc901e1406b8f764f6fb19dac\n"
                    "        with:\n          version: 2026.7.11\n",
                ),
                (
                    "github-script",
                    "      - uses: actions/github-script@60a0d83039c74a4aee543508d2ffcb1c3799cdea\n"
                    "        with:\n          script: console.log('x')\n",
                ),
            )
        ),
        *(
            pytest.param(PUBLISH_DOCKER, '--image "$IMAGE"', f"--image '{value}'", id=f"shell-{name}")
            for name, value in (
                ("index", "${{ matrix['platform'] }}"),
                ("format", "${{ format('{0}', matrix.platform) }}"),
                ("json", "${{ toJSON(matrix) }}"),
                ("upper", "${{ MATRIX.platform }}"),
                ("event", "${{ github.event.release.body }}"),
                ("open", "${{ inputs.version"),
            )
        ),
        pytest.param(PUBLISH_DOCKER, "jobs:\n", "env:\n  BASH_ENV: x.sh\njobs:\n", id="publisher-workflow-env"),
        pytest.param(
            PUBLISH_DOCKER,
            "jobs:\n",
            "defaults:\n  run:\n    working-directory: packages/sie_server\njobs:\n",
            id="publisher-workflow-directory",
        ),
        pytest.param(
            PUBLISH_DOCKER,
            "          IMAGE: ghcr.io/superlinked/sie-server:",
            "          BASH_ENV: packages/x.sh\n          IMAGE: ghcr.io/superlinked/sie-server:",
            id="publisher-step-loader",
        ),
        pytest.param(
            PUBLISH_DOCKER,
            "      - name: Publish only the retained tested image; reject different existing bytes\n        env:\n"
            "          IMAGE: ghcr.io/superlinked/sie-server:",
            "      - name: Publish only the retained tested image; reject different existing bytes\n"
            "        working-directory: packages/sie_server\n        env:\n"
            "          IMAGE: ghcr.io/superlinked/sie-server:",
            id="publisher-step-directory",
        ),
        pytest.param(
            PUBLISH_HELM,
            "    environment: helm\n",
            "    environment: helm\n    defaults:\n      run:\n        working-directory: packages\n",
            id="publisher-job-directory",
        ),
        pytest.param(
            PUBLISH_HELM,
            "    environment: helm\n",
            "    environment: helm\n    container: python:3.12\n",
            id="container",
        ),
        pytest.param(
            PUBLISH_HELM,
            "      - name: Publish and verify the same chart bytes",
            "      - uses: actions/checkout@93cb6efe18208431cddfb8368fd83d5badbf9bfd # v5\n"
            "        with:\n          ref: main\n          persist-credentials: false\n"
            "      - name: Publish and verify the same chart bytes",
            id="second-checkout",
        ),
        pytest.param(
            PUBLISH_HELM,
            "      - name: Publish and verify the same chart bytes",
            "      - uses: jdx/mise-action@c37c93293d6b742fc901e1406b8f764f6fb19dac # v2\n"
            "        with:\n          version: 2026.7.11\n          install: false\n          cache: false\n"
            "      - name: Publish and verify the same chart bytes",
            id="second-mise-unpinned",
        ),
        *(
            pytest.param(
                PUBLISH_HELM,
                PUBLISH_STEP,
                "      - uses: jdx/mise-action@c37c93293d6b742fc901e1406b8f764f6fb19dac # v2\n"
                "        with:\n          version: 2026.7.11\n"
                "          sha256: d31578a16ae2708385249b439c95533068e04b9507a118e905aa6768905671fc\n"
                f"{extra}{PUBLISH_STEP}",
                id=f"second-mise-{name}",
            )
            for name, extra in (
                ("reads-config", "          install: false\n          cache: false\n"),
                ("installs", "          cache: false\n        env:\n          MISE_NO_CONFIG: '1'\n"),
                (
                    "commented-config",
                    "          install: false\n          cache: false\n        env:\n"
                    "          MISE_NO_CONFIG: '0'\n          # MISE_NO_CONFIG: '1'\n",
                ),
                (
                    "expression-env",
                    "          install: false\n          cache: false\n        env: ${{ fromJSON(inputs.version) }}\n",
                ),
                ("list-env", "          install: false\n          cache: false\n        env: [MISE_NO_CONFIG]\n"),
            )
        ),
        pytest.param(
            RELEASE,
            "    timeout-minutes: 10\n    outputs:\n      sha:",
            '    timeout-minutes: 10\n    "env": {BASH_ENV: x.sh}\n    outputs:\n      sha:',
            id="prepare-quoted-env",
        ),
        pytest.param(
            RELEASE,
            "    timeout-minutes: 10\n    outputs:\n      sha:",
            "    timeout-minutes: 10\n    container: python:3.12\n    outputs:\n      sha:",
            id="prepare-container",
        ),
        pytest.param(
            RELEASE,
            PREPARE_GUARD,
            "        working-directory: packages\n" + PREPARE_GUARD,
            id="prepare-directory",
        ),
    ],
)
def test_contract_rejects_weakened_release_workflows(monkeypatch, tmp_path, path, old, new):
    for entry in contract.ROOT.iterdir():
        if entry.name not in {".git", ".github"}:
            (tmp_path / entry.name).symlink_to(entry)
    shutil.copytree(contract.ROOT / ".github", tmp_path / ".github")
    monkeypatch.setattr(contract, "ROOT", tmp_path)
    monkeypatch.setattr(contract, "candle_source_errors", list)
    assert contract.validate() == []
    workflow = tmp_path / path
    text = workflow.read_text()
    assert old in text
    workflow.write_text(text.replace("jobs:\n", new_job(""), 1))
    assert contract.validate() == []
    workflow.write_text(text.replace(old, new, 1))
    assert contract.validate()


def test_contract_reads_and_refuses_a_hidden_workflow(monkeypatch, tmp_path):
    (tmp_path / ".github/workflows").mkdir(parents=True)
    workflow = "on: push\npermissions: {}\njobs:\n  extra:\n    runs-on: ubuntu-24.04\n"
    assert contract.workflow_authority_errors({".github/workflows/x.yml": workflow}) == []
    assert contract.workflow_authority_errors({".github/workflows/.x.yml": workflow})
    (tmp_path / ".github/workflows/.x.yml").write_text(workflow)
    monkeypatch.setattr(contract, "ROOT", tmp_path)
    assert list(contract.workflow_texts()) == [".github/workflows/.x.yml"]


@pytest.mark.parametrize(
    "script",
    [
        "tools/ci/release_guard.py",
        "tools/ci/release_artifact.py",
        "tools/ci/distributions.py",
        "tools/ci/release_recovery.py",
        "tools/ci/publish_helm_archive.py",
        "tools/mise_tasks/docker_task.py",
    ],
)
def test_publisher_scripts_need_only_the_reviewed_directories(tmp_path, script):
    for directory in ("tools/ci", "tools/mise_tasks"):
        shutil.copytree(contract.ROOT / directory, tmp_path / directory, ignore=shutil.ignore_patterns("tests"))
    for planted in ("tools/__init__.py", "argparse.py", "json.py", "release_guard.py", "sitecustomize.py"):
        (tmp_path / planted).write_text("raise SystemExit('planted')\n")
    # -S leaves out installed packages: a publisher has no project environment.
    command = [sys.executable, "-S", "-B", script, "--help"]
    result = subprocess.run(command, cwd=tmp_path, check=False, capture_output=True, text=True)  # noqa: S603
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_job_authority_ignores_comments():
    comment = "# This job does not need packages: write."
    workflow = f"on: push\npermissions: {{}}\njobs:\n  extra:\n    {comment}\n    runs-on: ubuntu-24.04\n"
    assert contract.workflow_authority_errors({"x.yml": workflow}) == []
    granted = workflow.replace(comment, "permissions: {packages: write}")
    assert contract.workflow_authority_errors({"x.yml": granted})


@pytest.mark.parametrize(
    ("line", "allowed"),
    [
        ("# No secrets or environment: needed, only contents: write elsewhere", True),
        ("timeout-minutes: 5 # no secrets, not packages: write", True),
        ("name: ${{ secrets.OTHER }}", False),
        ("name: ${{ SECRETS['OTHER'] }} # note", False),
        ("secrets: inherit # note", False),
        ("if: secrets.OTHER != '' # note", False),
        ("# ${{ secrets.OTHER }}", True),
        ("steps:\n      - run: |\n          # ${{ secrets.OTHER }}", False),
        ("environment: pypi # note", False),
        ("permissions: write-all # note", False),
        ("permissions:\n      contents: # note\n        write", False),
        ("name: \"${{ format('{0}\n      # b', secrets.OTHER)\n      }}\"", False),
        ('name: "${{ \\x73ecrets.OTHER }}"', False),
        ('"\\x65nvironment": pypi', False),
        ("environment: {name: pypi}", False),
        ("env: &shared {KEY: value}\n    with: *shared", False),
        ("name: Verify that no secrets are needed", True),
        ("secrets: {name: value}", False),
        ("env: {KEY: a, KEY: b}", False),
        ("env: {<<: {KEY: a}}", False),
        ("env: &loop {KEY: *loop}", False),
        ("env: [", False),
    ],
)
def test_job_authority_reads_yaml_values_but_not_comments(line, allowed):
    workflow = f"on: push\npermissions: {{}}\njobs:\n  extra:\n    {line}\n    runs-on: ubuntu-24.04\n"
    assert (contract.workflow_authority_errors({"x.yml": workflow}) == []) is allowed


@pytest.mark.parametrize(
    ("reply", "gh_status", "expected"), [("false", 0, "hold=false\n"), ("", 0, ""), ("true", 1, "")]
)
def test_release_pr_hold_reads_the_review_decision_or_fails(tmp_path, reply, gh_status, expected):
    step = contract.RELEASE_PR_HOLD_STEP
    result, call, output = run_workflow_step(tmp_path, step, gh_reply=reply, gh_status=gh_status)
    assert "--state open --base main --head release-please--branches--main" in call
    assert (result.returncode == 0) is bool(expected)
    assert output == expected


def release_pr_hold(tmp_path, landed, body, version):
    work, remote, fake_bin, output = (tmp_path / name for name in ("work", "remote.git", "bin", "output"))
    fake_bin.mkdir()
    (fake_bin / "gh").write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = pr ]; then echo true; exit 0; fi\n'
        '[[ "$2" == repos/owner/repo/commits/*/pulls && -n "${PR_BODY+set}" ]] || exit 1\n'
        'printf "%s\\n" "$PR_BODY"\n'
    )
    (fake_bin / "gh").chmod(0o755)
    env = {
        **{name: value for name, value in os.environ.items() if name != "PR_BODY"},
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GITHUB_OUTPUT": str(output),
        "GITHUB_REPOSITORY": "owner/repo",
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
        **({} if body is None else {"PR_BODY": body}),
    }

    def git(*args):
        command = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args]
        subprocess.run(command, cwd=work, env=env, check=True, capture_output=True)  # noqa: S603

    work.mkdir()
    (work / ".release-please-manifest.json").write_text(json.dumps({".": version}))
    git("init", "-q", "-b", "main")
    git("commit", "-q", "--allow-empty", "-m", "feat!: already in the release PR")
    git("checkout", "-q", "-b", "release-please--branches--main")
    git("commit", "-q", "--allow-empty", "-m", "chore(main): release 0.12.0")
    git("clone", "-q", "--bare", ".", str(remote))
    git("remote", "add", "origin", str(remote))
    git("checkout", "-q", "main")
    for message in landed:
        git("commit", "-q", "--allow-empty", "-m", message)
    command = ["bash", "-c", textwrap.dedent(contract.RELEASE_PR_HOLD_STEP.partition("run: |\n")[2])]
    result = subprocess.run(command, cwd=work, env=env, check=False, capture_output=True)  # noqa: S603
    assert (result.returncode == 0) is output.exists()
    return output.read_text() if output.exists() else None


@pytest.mark.parametrize(
    ("landed", "body", "hold"),
    [
        ([], "feat!: in a PR that did not land", "true"),
        (["fix(sdk): correct a value", "docs: explain"], "An ordinary description!", "true"),
        (["feat(sdk)!: remove a call", "fix: later"], "", "false"),
        (["ci2!: rename"], "", "false"),
        (["build-deps!: raise a floor"], "", "false"),
        (["feat.core(api)!: remove a call"], "", "false"),
        (["chore: prepare\n\nRelease-As: 1.0.0"], "", "false"),
        (["chore: prepare"], "BEGIN_COMMIT_OVERRIDE\nchore: x\n\nrelease-as: 1.0.0\nEND_COMMIT_OVERRIDE", "false"),
        (["chore: prepare"], "BEGIN_COMMIT_OVERRIDE feat!: change END_COMMIT_OVERRIDE", "false"),
        (["chore: prepare"], "BEGIN_NESTED_COMMIT feat!: change END_NESTED_COMMIT", "false"),
        (["feat: change\n\nBREAKING CHANGE: the default differs"], "", "false"),
        (["feat: change\n\nMigration: BREAKING-CHANGE: the default differs"], "", "false"),
        (["feat: change"], "BEGIN_COMMIT_OVERRIDE\nfeat!: change\nEND_COMMIT_OVERRIDE", "false"),
        (["feat: change"], None, None),
    ],
)
def test_approved_release_pr_is_refreshed_only_when_its_version_may_change(tmp_path, landed, body, hold):
    assert release_pr_hold(tmp_path, landed, body, "0.11.7") == (hold and f"hold={hold}\n")


@pytest.mark.parametrize(
    ("version", "landed", "hold"),
    [
        ("0.11.7", "feat(sdk): add a call", "true"),
        ("1.0.0", "feat(sdk): add a call", "false"),
        ("10.2.0", "feature: add a call", "false"),
        ("1.0.0", "fix(sdk): correct a feat: value", "true"),
    ],
)
def test_a_feature_refreshes_an_approved_release_pr_from_the_first_major_version(tmp_path, version, landed, hold):
    assert release_pr_hold(tmp_path, [landed], "", version) == f"hold={hold}\n"


def test_authoring_no_longer_assumes_release_sha_is_push_sha():
    jobs = contract.workflow_job_blocks(".github/workflows/release.yml")
    assert 'test "$RELEASE_SHA" = "$EXPECTED_SHA"' not in jobs["release-please"]
    consumers = {name for name, block in jobs.items() if "needs.release-please" in block}
    assert consumers == {"release-locks", "release-pr-update"}
    assert "release_guard.py prepare" in jobs["prepare"]


def test_prereleases_are_ignored_by_prepare_and_completion():
    jobs = contract.workflow_job_blocks(".github/workflows/release.yml")
    for job in ("prepare", "complete"):
        condition = contract.job_scalar(jobs[job], "if")
        assert "github.event_name == 'release'" in condition
        assert "github.event.action == 'published'" in condition
        assert "github.event.release.draft == false" in condition
        assert "github.event.release.prerelease == false" in condition


@pytest.mark.parametrize("result", ["success", "failure", "cancelled", "skipped"])
def test_actual_release_completion_script_rejects_non_success(monkeypatch, result):
    block = contract.workflow_job_blocks(".github/workflows/release.yml")["complete"]
    script = re.search(r"python3 - <<'PY'\n(.*?)\n\s+PY", block, re.DOTALL)
    assert script is not None
    results = {
        family: {"result": "success"}
        for family in (
            "prepare",
            "artifacts-ready",
            "python-publish",
            "npm-publish",
            "docker",
            "helm",
            "audio",
            "native",
            "sbom",
        )
    }
    results["native"]["result"] = result
    monkeypatch.setenv("RESULTS", json.dumps(results))
    code = compile(textwrap.dedent(script.group(1)), "release-complete", "exec")
    if result == "success":
        exec(code, {})  # noqa: S102
    else:
        with pytest.raises(SystemExit, match="Incomplete release"):
            exec(code, {})  # noqa: S102


def test_candle_and_docker_release_source_closure() -> None:
    assert contract.candle_source_errors() == []
    assert contract.docker_copy_errors() == []
    assert contract.docker_release_errors() == []


def test_helm_release_follows_verified_images() -> None:
    assert contract.helm_release_errors() == []


def test_helm_release_must_package_the_staged_and_validated_catalog(monkeypatch) -> None:
    read_text = Path.read_text

    def unstaged_package(path, *args, **kwargs):
        text = read_text(path, *args, **kwargs)
        if path == contract.ROOT / ".github/workflows/release-helm.yml":
            text = text.replace(
                "mise run helm -- package --destination artifact",
                "mise exec -- helm package deploy/helm/sie-cluster --destination artifact",
            )
        return text

    monkeypatch.setattr(Path, "read_text", unstaged_package)
    assert any("mise run helm -- package" in error for error in contract.helm_release_errors())


def test_public_release_app_hands_final_pr_head_to_ci() -> None:
    assert contract.release_app_errors() == []


def test_release_authoring_is_default_off_until_its_app_is_configured() -> None:
    block = contract.workflow_job_blocks(".github/workflows/release.yml")["release-please"]
    condition = contract.job_scalar(block, "if")
    assert condition is not None
    assert "vars.PUBLIC_RELEASE_AUTOMATION_ENABLED == 'true'" in condition
    assert "vars.PUBLIC_RELEASE_AUTOMATION_ENABLED != 'false'" not in condition
    assert "PUBLIC_RELEASE_PUBLISHING_ENABLED" not in condition
    assert contract.release_automation_gate_errors(condition) == []

    gate = "vars.PUBLIC_RELEASE_AUTOMATION_ENABLED == 'true'"
    for unsafe in (
        condition.replace(gate, "vars.PUBLIC_RELEASE_AUTOMATION_ENABLED != 'false'"),
        f"{condition} || true",
        condition.replace(gate, f"({gate} || vars.PUBLIC_RELEASE_AUTOMATION_ENABLED == '')"),
    ):
        assert contract.release_automation_gate_errors(unsafe)


def test_native_audio_asset_matches_downstream_browser_download_contract() -> None:
    version, filename, url = contract.audio_release_contract()
    assert filename == f"sie_audio_prep-{version}-cp312-abi3-manylinux_2_28_x86_64.whl"
    assert url == f"https://github.com/superlinked/sie/releases/download/v{version}/{filename}"
    assert contract.audio_release_errors() == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ('f"a-{AUDIO_PREP_VERSION}.whl"', "a-1.2.3.whl"),
        ('"a-{AUDIO_PREP_VERSION}.whl"', "a-{AUDIO_PREP_VERSION}.whl"),
        ('"a-1.2.3.whl"', "a-1.2.3.whl"),
    ],
)
def test_native_audio_filename_is_read_as_python_reads_it(tmp_path, monkeypatch, value, expected):
    package = tmp_path / "packages/sie_audio_prep"
    package.mkdir(parents=True)
    (package / "build_wheel.py").write_text(
        'AUDIO_PREP_VERSION = "1.2.3"  # x-release-please-version\n'
        f'AUDIO_WHEEL_COMPATIBILITY = "manylinux_2_28"\nAUDIO_WHEEL_FILENAME = {value}\n'
    )
    monkeypatch.setattr(contract, "ROOT", tmp_path)
    assert contract.audio_release_contract()[:2] == ("1.2.3", expected)


@pytest.mark.parametrize("suffix", [' + "x"', ' "x"', ".lower()"])
@pytest.mark.parametrize("name", ["AUDIO_PREP_VERSION", "AUDIO_WHEEL_FILENAME"])
def test_native_audio_constants_must_be_plain_strings(tmp_path, monkeypatch, name, suffix):
    source = (contract.ROOT / "packages/sie_audio_prep/build_wheel.py").read_text()
    changed, count = re.subn(rf'^({name} = f?"[^"]*")', lambda match: match[1] + suffix, source, flags=re.MULTILINE)
    assert count == 1
    package = tmp_path / "packages/sie_audio_prep"
    package.mkdir(parents=True)
    (package / "build_wheel.py").write_text(changed)
    monkeypatch.setattr(contract, "ROOT", tmp_path)
    with pytest.raises(ValueError, match=name):
        contract.audio_release_contract()


def test_native_audio_builder_installs_exact_rust_and_never_clobbers() -> None:
    workflow = (contract.ROOT / ".github/workflows/release-audio.yml").read_text()
    uploader = (contract.ROOT / "tools/ci/upload_native_release_asset.bash").read_text()
    assert contract.AUDIO_MANYLINUX_IMAGE in workflow
    assert "version: 2026.7.11" in workflow
    assert "mise --no-config install python@3.12.12 uv@0.5.31 zig@0.13.0 rust@1.98.1" in workflow
    assert "rust@1.98.1 -- rustc --version" in workflow
    assert "rust@1.98.1 -- cargo --version" in workflow
    assert "--clobber" not in workflow
    assert "--clobber" not in uploader
    assert "sha256sum" in uploader


def test_native_audio_uploader_accepts_only_missing_or_identical_asset(tmp_path: Path) -> None:
    local_sha = hashlib.sha256(b"validated native wheel bytes").hexdigest()

    identical, identical_marker, _ = run_audio_uploader(
        tmp_path / "identical", asset_mode="present", remote_sha=local_sha
    )
    assert identical.returncode == 0, identical.stderr
    assert not identical_marker.exists()

    conflicting, conflicting_marker, _ = run_audio_uploader(
        tmp_path / "conflicting", asset_mode="present", remote_sha="0" * 64
    )
    assert conflicting.returncode != 0
    assert not conflicting_marker.exists()

    missing, missing_marker, calls = run_audio_uploader(
        tmp_path / "missing", asset_mode="missing", remote_sha=local_sha
    )
    assert missing.returncode == 0, missing.stderr
    assert missing_marker.is_file()
    assert calls.read_text().startswith("release upload --repo superlinked/sie v0.7.4 ")
    assert "--clobber" not in calls.read_text()
