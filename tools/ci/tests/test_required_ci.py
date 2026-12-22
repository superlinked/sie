from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from tools.ci import required_ci

ROOT = Path(__file__).resolve().parents[3]


def successful_needs():
    return {name: {"result": "success"} for name in required_ci.MANDATORY_JOBS}


def test_every_mandatory_lane_must_succeed():
    assert required_ci.failures(successful_needs()) == []


@pytest.mark.parametrize("name", required_ci.MANDATORY_JOBS)
@pytest.mark.parametrize("result", ["failure", "cancelled", "skipped", "neutral", "timed_out", "", None])
def test_any_non_success_result_is_rejected(name, result):
    needs = successful_needs()
    needs[name]["result"] = result
    assert required_ci.failures(needs) == [f"{name}: {result}"]


@pytest.mark.parametrize("name", required_ci.MANDATORY_JOBS)
def test_missing_lane_is_rejected(name):
    needs = successful_needs()
    del needs[name]
    assert required_ci.failures(needs) == [f"{name}: missing"]


@pytest.mark.parametrize(("result", "code"), [("success", 0), ("skipped", 1), ("cancelled", 1), ("failure", 1)])
def test_gate_process_exit_status(result, code):
    needs = successful_needs()
    needs["python"]["result"] = result
    completed = subprocess.run(
        [sys.executable, str(ROOT / "tools/ci/required_ci.py")],
        env={**os.environ, "NEEDS": json.dumps(needs)},
        check=False,
        capture_output=True,
    )
    assert completed.returncode == code


def test_ci_mandatory_graph_and_permissions():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    jobs = workflow["jobs"]
    assert set(jobs) == {*required_ci.MANDATORY_JOBS, "required"}
    assert set(jobs["required"]["needs"]) == set(required_ci.MANDATORY_JOBS)
    assert jobs["required"]["if"] == "${{ always() }}"
    assert workflow["permissions"] == {"contents": "read"}
    for name in required_ci.MANDATORY_JOBS:
        assert "if" not in jobs[name]
        assert "environment" not in jobs[name]
        assert "secrets" not in jobs[name]
        if "runs-on" in jobs[name]:
            assert re.fullmatch(r"blacksmith-[248]vcpu-ubuntu-2404", jobs[name]["runs-on"])
        for step in jobs[name].get("steps", []):
            if "uses" in step:
                assert re.fullmatch(r"[\w/-]+@[a-f0-9]{40}", step["uses"])
    serialized = json.dumps(workflow)
    for forbidden in ("pull_request_target", "id-token", "secrets.", "classify_paths", "BENCHMARK"):
        assert forbidden not in serialized


def test_required_check_reports_on_merge_queue_groups():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    triggers = workflow.get("on", workflow.get(True))
    assert triggers == {"pull_request": None, "merge_group": None, "push": {"branches": ["main"]}}
    assert workflow["concurrency"] == {
        "group": "ci-${{ github.workflow }}-${{ github.event.pull_request.number || github.ref }}",
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }
    jobs = workflow["jobs"]
    assert jobs["required"]["name"] == "CI / Required"
    for name in required_ci.MANDATORY_JOBS:
        documents = [jobs[name]]
        if jobs[name].get("uses", "").startswith("./"):
            assert jobs[name]["with"]["source_ref"] == "${{ github.sha }}"
            called = yaml.safe_load((ROOT / jobs[name]["uses"]).read_text())
            assert all("if" not in job for job in called["jobs"].values())
            documents.append(called)
        for context in ("github.event.pull_request", "github.head_ref", "github.base_ref", "HEAD_REF", "BASE_REF"):
            assert all(context not in json.dumps(document) for document in documents), (name, context)


def test_unit_test_shards_cover_every_test_once():
    """The python job and the two server shards split the unit tests without a gap or an overlap."""
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    server = "packages/sie_server/tests"
    selections = [step["run"] for step in jobs["python"]["steps"] if step.get("run", "").startswith("mise run test ")]
    # A glob, because pytest never ignores a directory that is itself a test path.
    assert selections == [f"mise run test -- --ignore-glob '{server}/*'"]
    shards = jobs["python-server-tests"]
    assert shards["strategy"]["fail-fast"] is False
    assert {shard["shard"]: shard["selection"] for shard in shards["strategy"]["matrix"]["include"]} == {
        "adapters": f"{server}/adapters",
        "other": f"--ignore-glob {server}/adapters {server}",
    }
    assert [step["run"] for step in shards["steps"] if "mise run test" in step.get("run", "")] == [
        "mise run test -- ${{ matrix.selection }}"
    ]


def test_bootstrap_builds_fresh_trees_and_checks_all_locks():
    """The bootstrap lane may restore the tool cache but must build the Python and pnpm trees itself."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    bootstrap = workflow["jobs"]["bootstrap"]
    setup = next(step for step in bootstrap["steps"] if step.get("uses", "").startswith("jdx/mise-action@"))
    # The tool cache may be restored (tools/init.sh still runs the install), but
    # the action itself installs nothing: the lane proves the repository's own
    # bootstrap, and the Python and pnpm trees must start empty.
    assert setup["with"] == {
        "version": "2026.5.5",
        "sha256": "3aaab5c05a8a94a93b42b4f581779bbd5c44ddb251e7f3639fc671ec5c6aab8a",
        "cache": True,
        "install": False,
    }
    script = (ROOT / "tools/ci/fresh_bootstrap.bash").read_text()
    assert "./tools/init.sh" in script
    assert "test ! -e .venv" in script
    assert "test ! -e node_modules" in script
    for lock in ("uv.lock", "pnpm-lock.yaml", "Cargo.lock"):
        assert lock in script
    assert "sha256sum --check" in script


def test_mise_workflow_setups_pin_concrete_versions():
    for path in sorted((ROOT / ".github/workflows").glob("*.y*ml")):
        workflow = yaml.safe_load(path.read_text())
        for name, job in workflow["jobs"].items():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("jdx/mise-action@"):
                    version = step.get("with", {}).get("version")
                    assert re.fullmatch(r"[0-9]{4}\.[0-9]+\.[0-9]+", str(version)), (
                        f"{path.name}: {name} must pin a concrete mise version"
                    )


def _ci_workflow_files() -> list:
    """ci.yml and every reusable workflow it calls."""
    ci = ROOT / ".github/workflows/ci.yml"
    called = [
        ROOT / job["uses"]
        for job in yaml.safe_load(ci.read_text())["jobs"].values()
        if job.get("uses", "").startswith("./")
    ]
    return [ci, *sorted(set(called))]


def test_pnpm_installs_prepare_local_native_builds():
    """Every job that may run `pnpm install` first runs tools/ci/pnpm_native_deps.bash."""
    script = (ROOT / "tools/ci/pnpm_native_deps.bash").read_text()
    assert "libvips-dev" in script
    assert re.search(r"node-gyp@\$\{NODE_GYP_VERSION\}", script)
    assert re.search(r"^NODE_GYP_VERSION=[0-9.]+$", script, re.MULTILINE)
    assert "npm_config_nodedir" in script
    assert 'echo "ONNXRUNTIME_NODE_INSTALL_CUDA=skip" >> "$GITHUB_ENV"' in script
    # The cold bootstrap lane has no tool installed when this runs: node is
    # installed serially, like tools/init.sh does, and nothing else lazily.
    assert "mise install --jobs=1 node" in script
    assert "mise exec -- " not in script
    assert all(
        line.startswith("mise exec --no-deps node -- ") for line in script.splitlines() if line.startswith("mise exec")
    )
    for path in _ci_workflow_files():
        workflow = yaml.safe_load(path.read_text())
        for name, job in workflow["jobs"].items():
            steps = job.get("steps", [])
            runs = [step.get("run", "") for step in steps]
            installs = "\n".join(runs)
            if (
                "pnpm install" not in installs
                and "fresh_bootstrap" not in installs
                and "distributions.py build npm" not in installs
            ):
                continue
            prepared = [i for i, run in enumerate(runs) if run == "bash tools/ci/pnpm_native_deps.bash"]
            assert prepared, f"{path.name}: {name} installs the pnpm workspace without preparing native builds"
            first_install = next(
                i
                for i, run in enumerate(runs)
                if "pnpm install" in run or "fresh_bootstrap" in run or "distributions.py build npm" in run
            )
            assert prepared[0] < first_install, f"{path.name}: {name} must prepare native builds before installing"


def test_mise_binary_prefetch_matches_every_action_version():
    """Every mise-action step pins the version and hash tools/ci/mise_binary.bash pre-places, and runs after it."""
    script = (ROOT / "tools/ci/mise_binary.bash").read_text()
    pinned = re.search(r"^MISE_VERSION=([0-9.]+)$", script, re.MULTILINE).group(1)
    digest = re.search(r"^MISE_SHA256_LINUX_X64=(\w+)$", script, re.MULTILINE).group(1)
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    for path in _ci_workflow_files():
        workflow = yaml.safe_load(path.read_text())
        for name, job in workflow["jobs"].items():
            steps = job.get("steps", [])
            for index, step in enumerate(steps):
                if not step.get("uses", "").startswith("jdx/mise-action@"):
                    continue
                assert str(step["with"]["version"]) == pinned, f"{path.name}: {name} pins a different mise"
                # The action hashes the binary it ends up with, whether this script
                # placed it, the cache restored it or the action downloaded it.
                assert step["with"].get("sha256") == digest, f"{path.name}: {name} must verify the mise binary"
                assert index > 0, f"{path.name}: {name} must fetch the mise binary before jdx/mise-action"
                assert steps[index - 1].get("run") == "bash tools/ci/mise_binary.bash", (
                    f"{path.name}: {name} must fetch the mise binary before jdx/mise-action"
                )


def test_mise_installs_skip_remote_version_lists():
    """Cached CI tools must install without listing remote versions, so every pin must be exact."""
    config = tomllib.loads((ROOT / "mise.toml").read_text())
    # mise-action caches only mise's data directory. Without prefer_offline,
    # `mise install` lists remote versions again on every run and fails when
    # the GitHub API is slow, even though nothing needs to be downloaded.
    assert config["settings"].get("prefer_offline") is True
    for tool, spec in config["tools"].items():
        for entry in spec if isinstance(spec, list) else [spec]:
            version = entry["version"] if isinstance(entry, dict) else entry
            assert re.fullmatch(r"\d+\.\d+\.\d+", version), f"mise.toml: {tool} must pin an exact version"


def test_mise_bootstrap_serializes_required_toolsets():
    # Unqualified `mise exec` installs missing tools outside install_args.
    for path in sorted((ROOT / ".github/workflows").glob("*.y*ml")):
        workflow = yaml.safe_load(path.read_text())
        for name, job in workflow["jobs"].items():
            for step in job.get("steps", []):
                if not step.get("uses", "").startswith("jdx/mise-action@"):
                    continue
                inputs = step.get("with", {})
                if inputs.get("install", True) is not False:
                    expected = ["--jobs=1"]
                    if path.name == "ci.yml" and name == "policy":
                        expected += ["python", "uv", "github:rhysd/actionlint"]
                    assert shlex.split(inputs.get("install_args", "")) == expected, (
                        f"{path.name}: {name} must serialize its tool install to avoid Node GPG races"
                    )


def test_policy_exec_does_not_lazily_install_unrelated_tools():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    policy = workflow["jobs"]["policy"]
    commands = [shlex.split(step["run"]) for step in policy["steps"] if "run" in step]
    assert commands.pop(0) == ["python3", "tools/ci/check_public_tree.py"]
    commands = [command for command in commands if command != ["bash", "tools/ci/mise_binary.bash"]]
    prefix = ["mise", "exec", "--no-deps", "python", "uv", "github:rhysd/actionlint", "--"]
    assert len(commands) == 3
    assert all(command[: len(prefix)] == prefix for command in commands)
    assert commands[0][len(prefix) :] == [
        "uv",
        "run",
        "--frozen",
        "--project",
        ".",
        "pytest",
        "-q",
        "tools/ci/tests/test_required_ci.py",
        "tools/ci/tests/test_public_tree.py",
    ]
    # Pytest options cannot skip the release contract here.
    assert commands[1][len(prefix) :] == [
        *("uv", "run", "--frozen", "--project", "."),
        *("python", "tools/ci/check_release_contract.py"),
    ]
    assert commands[2][len(prefix)] == "actionlint"


@pytest.mark.parametrize("install_status", [0, 1])
def test_init_serializes_install_and_stops_on_failure(tmp_path, install_status):
    log = tmp_path / "mise.log"
    mise = tmp_path / "mise"
    mise.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$*" >> "$MISE_TEST_LOG"\n'
        'if [ "$1" = install ]; then exit "$MISE_TEST_INSTALL_STATUS"; fi\n'
    )
    mise.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "tools/init.sh")],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "MISE_TEST_LOG": str(log),
            "MISE_TEST_INSTALL_STATUS": str(install_status),
        },
        capture_output=True,
        check=False,
    )
    assert result.returncode == install_status
    expected = ["trust", "install --jobs=1"]
    if install_status == 0:
        expected.append("run full-sync")
    assert log.read_text().splitlines() == expected


@pytest.mark.parametrize(("mutate_lock", "old_venv", "code"), [(False, False, 0), (True, False, 1), (False, True, 1)])
def test_bootstrap_rejects_reused_environment_and_changed_lock(tmp_path, mutate_lock, old_venv, code):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    for lock in ("uv.lock", "pnpm-lock.yaml", "Cargo.lock"):
        (tmp_path / lock).write_text("committed-lock\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "uv.lock", "pnpm-lock.yaml", "Cargo.lock"], check=True)
    (tmp_path / "tools").mkdir()
    init = tmp_path / "tools/init.sh"
    init.write_text("#!/bin/sh\n" + ("printf changed > uv.lock\n" if mutate_lock else ":\n"))
    init.chmod(0o755)
    if old_venv:
        (tmp_path / ".venv").mkdir()
    result = subprocess.run(
        ["bash", str(ROOT / "tools/ci/fresh_bootstrap.bash")], cwd=tmp_path, capture_output=True, check=False
    )
    assert result.returncode == code


def test_typescript_build_precedes_typecheck():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    commands = [step.get("run") for step in workflow["jobs"]["typescript"]["steps"]]
    assert commands.index("mise run ts -- build") < commands.index("mise run ts -- typecheck")


def test_contracts_regenerate_both_openapi_documents_before_exact_diff():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    commands = [step.get("run", "") for step in workflow["jobs"]["contracts"]["steps"]]
    generation = commands.index("mise run openapi")
    diff = next(
        index
        for index, command in enumerate(commands)
        if "git diff --exit-code" in command and "packages/sie_server/openapi.json" in command
    )
    assert generation < diff
    assert shlex.split(commands[diff]) == [
        "git",
        "diff",
        "--exit-code",
        "--",
        "packages/sie_server/openapi.json",
        "packages/sie_gateway/openapi.json",
    ]


def test_helm_renders_each_cloud_overlay():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    commands = [step.get("run", "") for step in workflow["jobs"]["helm"]["steps"]]
    assert "mise run helm -- template --set payloadStore.enabled=false >/dev/null" in commands
    overlay_command = next(command for command in commands if "for values in" in command)
    for overlay in ("values-aws.yaml", "values-gke.yaml", "values-aks.yaml", "values-ack.yaml"):
        assert overlay_command.count(overlay) == 1
    assert "--set payloadStore.enabled=false" in overlay_command


def test_helm_render_tests_run_after_chart_dependencies():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    helm_commands = [step.get("run", "") for step in workflow["jobs"]["helm"]["steps"]]
    render_tests = "mise exec -- uv run --frozen --project . pytest -q tools/ci/tests/test_helm_render.py"
    assert helm_commands.index("mise run helm -- dependencies") < helm_commands.index(render_tests)
    python_commands = [step.get("run", "") for step in workflow["jobs"]["python"]["steps"]]
    assert any("--ignore tools/ci/tests/test_helm_render.py" in command for command in python_commands)


def test_tasks_after_sync_skip_their_own_lock_check():
    """A job verifies uv.lock once, in sync, before it tells the later tasks to skip the check."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    marker = 'echo "SIE_LOCK_VERIFIED=1" >> "$GITHUB_ENV"'
    marked = 0
    for name, job in workflow["jobs"].items():
        commands = [step.get("run", "") for step in job.get("steps", [])]
        if marker in commands:
            marked += 1
            assert commands[commands.index(marker) - 1] == "mise run sync", name
    assert marked == 2
    assert "SIE_LOCK_VERIFIED" not in workflow.get("env", {})
    sync = (ROOT / "tools/mise_tasks/sync.bash").read_text()
    assert "\nmise exec -- uv lock --check --project .\n" in sync
    for task in ("lint", "typecheck", "test", "test-integrations", "openapi"):
        script = (ROOT / f"tools/mise_tasks/{task}.bash").read_text()
        checks = [line.strip() for line in script.splitlines() if "uv lock --check" in line]
        assert len(checks) == 1, task
        assert checks[0].startswith('[[ -n "${SIE_LOCK_VERIFIED:-}" ]] || mise exec '), task


def test_cpu_lane_uses_cpu_stack_task():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    commands = [step.get("run") for step in workflow["jobs"]["cpu-stack"]["steps"] if "run" in step]
    assert commands == ["bash tools/ci/mise_binary.bash", "mise run cpu-stack"]


STANDALONE_DENY = [
    *("mise", "exec", "--", "cargo-deny", "--locked"),
    *("--manifest-path", "packages/sie_server_rust/Cargo.toml", "--all-features", "--config", "deny.toml", "check"),
]


def test_rust_audits_both_committed_dependency_graphs():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    commands = [shlex.split(step.get("run", "")) for step in workflow["jobs"]["rust-checks"]["steps"]]
    assert ["mise", "run", "gateway-deny", "--", "bans,licenses,sources"] in commands
    assert [*STANDALONE_DENY, "bans", "licenses", "sources"] in commands
    script = (ROOT / "tools/ci/rust_advisories.bash").read_text().replace("\\\n", " ")
    commands = [shlex.split(line) for line in script.splitlines()]
    assert ["mise", "run", "gateway-deny", "--", "advisories"] in commands
    assert [*STANDALONE_DENY, "advisories"] in commands


@pytest.mark.parametrize(
    ("changed", "audited"),
    [
        ("Cargo.lock", True),
        ("packages/sie_server_rust/Cargo.lock", True),
        ("deny.toml", True),
        ("packages/sie_gateway/src/main.rs", False),
        (None, True),  # no first parent to compare with
    ],
)
def test_rust_checks_audit_advisories_when_the_dependencies_change(tmp_path, changed, audited):
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    steps = workflow["jobs"]["rust-checks"]["steps"]
    assert steps[0]["with"]["fetch-depth"] == 2
    script = next(step["run"] for step in steps if "rust_advisories.bash" in step.get("run", ""))

    def git(*args):
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    def commit(name):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("changed\n")
        git("add", name)
        git("commit", "-m", name)

    git("init", "--initial-branch=main")
    commit("README.md")
    if changed is not None:
        # CI tests a merge of the change into main, where main may have changed the dependencies too.
        git("switch", "-c", "change")
        commit(changed)
        git("switch", "main")
        commit("Cargo.lock" if changed != "Cargo.lock" else "deny.toml")
        git("merge", "--no-ff", "--no-edit", "change")
    audit = tmp_path / "tools/ci/rust_advisories.bash"
    audit.parent.mkdir(parents=True)
    audit.write_text("touch audited\n")
    subprocess.run(["bash", "-e", "-c", script], cwd=tmp_path, check=True)
    assert (tmp_path / "audited").exists() is audited


def test_advisories_workflow_audits_main_every_day():
    workflow = yaml.safe_load((ROOT / ".github/workflows/advisories.yml").read_text())
    triggers = workflow.get("on", workflow.get(True))
    assert triggers == {"schedule": [{"cron": "41 4 * * *"}], "workflow_dispatch": None}
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["rust"]
    assert not {"if", "continue-on-error"} & job.keys()
    assert job["steps"][-1] == {"run": "bash tools/ci/rust_advisories.bash"}


CUDA13_SHARED_PATHS = {
    ".github/workflows/cuda13-bundle-image.yml",
    "tools/ci/bundle_lock.py",
    "tools/ci/cuda13_image_smoke.py",
    "tools/ci/engine_launch_contract.py",
    "tools/ci/engine_launch_probe.py",
    "conformance/engine-flags/**",
    "Cargo.toml",
    "Cargo.lock",
    "uv.lock",
    "packages/sie_audio_prep/**",
    "packages/sie_gateway/**",
    "packages/sie_server_sidecar/**",
    "packages/sie_telemetry/**",
    "packages/sie_sdk/pyproject.toml",
    "packages/sie_sdk/src/**",
    "packages/sie_server/Dockerfile.cuda13",
    "packages/sie_server/src/**",
    "packages/sie_server/bundle-locks/**",
    "packages/sie_server/bundles/**",
    "packages/sie_server/models/**",
    "packages/sie_server/pyproject.toml",
}

CUDA_CALLERS = {
    "cuda13-sglang-cu130.yml": {
        "bundle": "sglang-cu130",
        "image-tag": "sie-cuda13-sglang-cu130:pr",
        "paths": CUDA13_SHARED_PATHS
        | {
            ".github/workflows/cuda13-sglang-cu130.yml",
            "packages/sie_server/bundles/sglang-cu130.yaml",
            "packages/sie_server/models/Qwen__Qwen3.6-27B.yaml",
            "packages/sie_server/models/Qwen__Qwen3.8-27B-FP8.yaml",
            "packages/sie_server/models/google__gemma-4-*.yaml",
            "packages/sie_server/src/sie_server/adapters/sglang/**",
        },
    },
    "cuda13-sglang-qwen4.yml": {
        "bundle": "sglang-qwen4",
        "image-tag": "sie-cuda13-sglang-qwen4:pr",
        "paths": CUDA13_SHARED_PATHS
        | {
            ".github/workflows/cuda13-sglang-qwen4.yml",
            "packages/sie_server/bundles/sglang-qwen4.yaml",
            "packages/sie_server/models/Qwen__Qwen4-*.yaml",
            "packages/sie_server/src/sie_server/adapters/sglang/**",
        },
    },
    "cuda13-tensorrt-llm.yml": {
        "bundle": "tensorrt-llm",
        "image-tag": "sie-cuda13-tensorrt-llm:pr",
        "paths": CUDA13_SHARED_PATHS
        | {
            ".github/workflows/cuda13-tensorrt-llm.yml",
            "packages/sie_server/bundles/tensorrt-llm.yaml",
            "packages/sie_server/src/sie_server/adapters/tensorrt_llm/**",
        },
    },
}


@pytest.mark.parametrize(("filename", "expected"), CUDA_CALLERS.items())
def test_cuda13_callers_have_exact_inputs_and_narrow_paths(filename, expected):
    workflow = yaml.safe_load((ROOT / ".github/workflows" / filename).read_text())
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"pull_request"}
    assert set(triggers["pull_request"]["paths"]) == expected["paths"]
    assert workflow["permissions"] == {"contents": "read"}
    assert set(workflow["jobs"]) == {"compatibility"}
    job = workflow["jobs"]["compatibility"]
    assert job["uses"] == "./.github/workflows/cuda13-bundle-image.yml"
    assert job["with"] == {"bundle": expected["bundle"], "image-tag": expected["image-tag"]}


def cuda13_image_sources() -> list[str]:
    text = (ROOT / "packages/sie_server/Dockerfile.cuda13").read_text().replace("\\\n", " ")
    sources = []
    for line in text.splitlines():
        words = line.split()
        if words[:1] != ["COPY"] or any(word.startswith("--from=") for word in words):
            continue
        sources += [word for word in words[1:-1] if not word.startswith("--")]
    return sources


@pytest.mark.parametrize("filename", CUDA_CALLERS)
def test_cuda13_caller_paths_cover_every_image_build_input(filename):
    workflow = yaml.safe_load((ROOT / ".github/workflows" / filename).read_text())
    patterns = workflow.get("on", workflow.get(True))["pull_request"]["paths"]
    sources = cuda13_image_sources()
    assert {"uv.lock", "packages/sie_server/bundle-locks", "tools/ci/bundle_lock.py"} <= {
        source.rstrip("/") for source in sources
    }
    for source in sources:
        path = ROOT / source
        for file in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if file.is_file():
                relative = file.relative_to(ROOT).as_posix()
                assert any(fnmatch.fnmatchcase(relative, pattern) for pattern in patterns), relative


def test_root_lock_only_change_runs_bundle_resolution_and_the_binding_test():
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert ci.get("on", ci.get(True))["pull_request"] is None
    resolution = [step.get("run", "") for step in ci["jobs"]["bundle-resolution"]["steps"]]
    assert any("tools/ci/bundle_lock.py check" in command for command in resolution)
    tooling = next(
        step["run"] for step in ci["jobs"]["python"]["steps"] if "pytest -q tools/ci/tests" in step.get("run", "")
    )
    assert "test_bundle_lock.py" not in tooling
    for filename in CUDA_CALLERS:
        workflow = yaml.safe_load((ROOT / ".github/workflows" / filename).read_text())
        patterns = workflow.get("on", workflow.get(True))["pull_request"]["paths"]
        assert any(fnmatch.fnmatchcase("uv.lock", pattern) for pattern in patterns), filename


@pytest.mark.parametrize(
    ("filename", "adapter_modules"),
    [
        ("cuda13-sglang-cu130.yml", ("sie_server.adapters.sglang.cuda13", "sie_server.adapters.sglang.gemma")),
        ("cuda13-sglang-qwen4.yml", ("sie_server.adapters.sglang.qwen4",)),
    ],
)
def test_sglang_cuda13_model_configs_are_covered_by_caller_paths(filename, adapter_modules):
    workflow = yaml.safe_load((ROOT / ".github/workflows" / filename).read_text())
    triggers = workflow.get("on", workflow.get(True))
    model_patterns = [
        path for path in triggers["pull_request"]["paths"] if path.startswith("packages/sie_server/models/")
    ]
    referenced_models = {
        str(path.relative_to(ROOT))
        for path in (ROOT / "packages/sie_server/models").glob("*.yaml")
        if any(module in path.read_text() for module in adapter_modules)
    }
    assert referenced_models
    assert all(any(fnmatch.fnmatch(model, pattern) for pattern in model_patterns) for model in referenced_models)


@pytest.mark.parametrize(
    ("filename", "group"),
    [
        (
            "cuda13-sglang-cu130.yml",
            "cuda13-sglang-cu130-${{ github.event.pull_request.number || github.ref }}",
        ),
        (
            "cuda13-sglang-qwen4.yml",
            "cuda13-sglang-qwen4-${{ github.event.pull_request.number || github.ref }}",
        ),
        (
            "cuda13-tensorrt-llm.yml",
            "cuda13-tensorrt-llm-${{ github.event.pull_request.number || github.ref }}",
        ),
    ],
)
def test_cuda13_callers_cancel_superseded_pr_runs(filename, group):
    workflow = yaml.safe_load((ROOT / ".github/workflows" / filename).read_text())
    assert workflow["concurrency"] == {"group": group, "cancel-in-progress": True}


def test_cuda13_reusable_workflow_is_read_only_pinned_and_build_only():
    workflow = yaml.safe_load((ROOT / ".github/workflows/cuda13-bundle-image.yml").read_text())
    triggers = workflow.get("on", workflow.get(True))
    inputs = triggers["workflow_call"]["inputs"]
    assert inputs == {
        "bundle": {"required": True, "type": "string"},
        "image-tag": {"required": True, "type": "string"},
    }
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["compatibility"]
    assert job["runs-on"] == "blacksmith-8vcpu-ubuntu-2404"
    assert job["timeout-minutes"] == 90
    assert [step.get("uses") for step in job["steps"] if "uses" in step] == [
        "actions/checkout@93cb6efe18208431cddfb8368fd83d5badbf9bfd",
        "useblacksmith/setup-docker-builder@9309da73a81f66976a6d750572e221508b1e2682",
        "useblacksmith/build-push-action@9b0579bbec7a6cad2f171596c57e7ac1e7658850",
        "actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02",
    ]
    build = next(step for step in job["steps"] if step.get("uses", "").startswith("useblacksmith/build-push-action@"))
    assert build["with"] == {
        "context": ".",
        "file": "packages/sie_server/Dockerfile.cuda13",
        "platforms": "linux/amd64",
        "build-args": "BUNDLE=${{ inputs.bundle }}\nSIE_SRC_REV=${{ github.sha }}\n",
        "tags": "${{ inputs.image-tag }}",
        "load": True,
        "push": False,
    }
    assert [step["run"] for step in job["steps"] if "run" in step] == [
        'python3 tools/ci/cuda13_image_smoke.py "${{ inputs.bundle }}" "${{ inputs.image-tag }}"',
        'python3 tools/ci/engine_launch_contract.py "${{ inputs.bundle }}" "${{ inputs.image-tag }}"'
        " --report-dir engine-launch",
    ]
    upload = job["steps"][-1]
    assert upload["if"] == "always()"
    assert upload["with"]["path"] == "engine-launch/"


def test_cuda13_workflows_have_no_privileged_or_unrelated_behavior():
    for filename in ("cuda13-bundle-image.yml", *CUDA_CALLERS):
        text = (ROOT / ".github/workflows" / filename).read_text()
        lowered = text.lower()
        for forbidden in (
            "pull_request_target",
            "secrets.",
            "docker login",
            "environment:",
            "docker push",
            "benchmark",
            "quality",
            "load-test",
        ):
            assert forbidden not in lowered
        workflow = yaml.safe_load(text)
        for job in workflow["jobs"].values():
            uses = [job.get("uses", ""), *(step.get("uses", "") for step in job.get("steps", []))]
            for action in filter(None, uses):
                assert action.startswith("./") or re.fullmatch(r"[\w/-]+@[a-f0-9]{40}", action)


def test_rust_cuda_image_workflow_covers_production_sources_on_pr_and_main_push():
    workflow = yaml.safe_load((ROOT / ".github/workflows/rust-cuda-image.yml").read_text())
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"pull_request", "push"}
    assert triggers["push"]["branches"] == ["main"]
    expected_paths = {
        ".github/workflows/rust-cuda-image.yml",
        ".github/workflows/release-docker.yml",
        ".dockerignore",
        "mise.toml",
        "packages/sie_server_rust/**",
        "packages/sie_telemetry/**",
        "tools/ci/rust_cuda_image_smoke.py",
        "tools/ci/tests/test_rust_cuda_image_smoke.py",
        "tools/ci/tests/test_required_ci.py",
        "tools/ci/tests/test_docker_task.py",
        "tools/mise_tasks/docker_task.py",
    }
    assert set(triggers["pull_request"]["paths"]) == expected_paths
    assert set(triggers["push"]["paths"]) == expected_paths
    assert workflow["concurrency"] == {
        "group": "rust-cuda-image-${{ github.event.pull_request.number || github.ref }}",
        "cancel-in-progress": True,
    }


def test_rust_cuda_image_workflow_validates_same_loaded_production_image_without_publication():
    workflow = yaml.safe_load((ROOT / ".github/workflows/rust-cuda-image.yml").read_text())
    assert workflow["permissions"] == {"contents": "read"}
    assert set(workflow["jobs"]) == {"compatibility"}
    job = workflow["jobs"]["compatibility"]
    assert job["runs-on"] == "blacksmith-8vcpu-ubuntu-2404"
    assert job["timeout-minutes"] == 90
    for key in ("if", "continue-on-error", "environment", "secrets", "permissions"):
        assert key not in job
    steps = job["steps"]
    assert [step["uses"] for step in steps if "uses" in step] == [
        "actions/checkout@93cb6efe18208431cddfb8368fd83d5badbf9bfd",
        "jdx/mise-action@c37c93293d6b742fc901e1406b8f764f6fb19dac",
        "useblacksmith/setup-docker-builder@9309da73a81f66976a6d750572e221508b1e2682",
        "useblacksmith/build-push-action@9b0579bbec7a6cad2f171596c57e7ac1e7658850",
    ]
    assert steps[0]["with"] == {"persist-credentials": False}
    build = steps[-2]
    assert build["with"] == {
        "context": ".",
        "file": "packages/sie_server_rust/Dockerfile.candle",
        "platforms": "linux/amd64",
        "build-args": "CUDA_COMPUTE_CAP=89",
        "labels": (
            "org.opencontainers.image.revision=${{ github.sha }}\n"
            "org.opencontainers.image.source=https://github.com/superlinked/sie\n"
        ),
        "tags": "sie-rust-cuda:ci",
        "load": True,
        "push": False,
    }
    assert steps[-1]["run"] == (
        'mise exec -- python tools/ci/rust_cuda_image_smoke.py sie-rust-cuda:ci --source-revision "$GITHUB_SHA"'
    )
    for step in steps:
        assert not {"if", "continue-on-error", "shell"}.intersection(step)
    serialized = json.dumps(workflow)
    for forbidden in ("pull_request_target", "id-token", "secrets.", "docker login", "docker push"):
        assert forbidden not in serialized
