#!/usr/bin/env python3
"""Validate the public version, artifact, and fail-closed publication contract."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import yaml

if __package__:
    from tools.ci import distributions, release_openapi
    from tools.ci.release_guard import SEED_VERSION, stable_version
else:
    # As a script, import from this directory only, never from the repository root.
    import distributions
    import release_openapi
    from release_guard import SEED_VERSION, stable_version

ROOT = Path(__file__).resolve().parents[2]
PYTHON_DISTRIBUTIONS = (
    "sie-sdk",
    "sie-server",
    "sie-config",
    "sie-mcp",
    "sie-langchain",
    "sie-llamaindex",
    "sie-haystack",
    "sie-dspy",
    "sie-crewai",
    "sie-chroma",
    "sie-cognee",
    "sie-lancedb",
    "sie-qdrant",
    "sie-weaviate",
)
NPM_PACKAGES = (
    "@superlinked/sie-sdk",
    "@superlinked/sie-chroma",
    "@superlinked/sie-cognee",
    "@superlinked/sie-langchain",
    "@superlinked/sie-llamaindex",
    "@superlinked/sie-lancedb",
)
PUBLIC_IMAGE_NAMES = {
    "sie-server",
    "sie-gateway",
    "sie-config",
    "sie-mcp",
    "sie-server-sidecar",
    "sie-server-rust",
}
EXTRA_VERSION_PATHS = {
    "packages/sie_sdk/pyproject.toml",
    "packages/sie_server/pyproject.toml",
    "packages/sie_config/pyproject.toml",
    "packages/sie_mcp/pyproject.toml",
    "packages/sie_mcp/server.json",
    "integrations/sie_langchain/pyproject.toml",
    "integrations/sie_llamaindex/pyproject.toml",
    "integrations/sie_haystack/pyproject.toml",
    "integrations/sie_dspy/pyproject.toml",
    "integrations/sie_crewai/pyproject.toml",
    "integrations/sie_chroma/pyproject.toml",
    "integrations/sie_cognee/pyproject.toml",
    "integrations/sie_lancedb/pyproject.toml",
    "integrations/sie_qdrant/pyproject.toml",
    "integrations/sie_weaviate/pyproject.toml",
    "packages/sie_ts_sdk/package.json",
    "integrations/sie_ts_chroma/package.json",
    "integrations/sie_ts_cognee/package.json",
    "integrations/sie_ts_langchain/package.json",
    "integrations/sie_ts_llamaindex/package.json",
    "integrations/sie_ts_lancedb/package.json",
    "packages/sie_ts_sdk/src/version.ts",
    "packages/sie_gateway/Cargo.toml",
    "packages/sie_server_sidecar/Cargo.toml",
    "packages/sie_audio_prep/Cargo.toml",
    "packages/sie_audio_prep/pyproject.toml",
    "packages/sie_audio_prep/build_wheel.py",
    "deploy/helm/sie-cluster/Chart.yaml",
}
OPENAPI_VERSION_PATHS = {
    "packages/sie_server/openapi.json",
    "packages/sie_gateway/openapi.json",
}
PLAIN_PATHS = r"((?:[\w.][\w./-]* )*[\w.][\w./-]*)"
CONTRACTS_OPENAPI_COMMANDS = (
    ("mise run openapi", re.compile(re.escape("- run: mise run openapi"))),
    ("git diff", re.compile(rf"- run: git diff --exit-code -- {PLAIN_PATHS}")),
)
SHELL_CONTROL_FLOW = frozenset(
    {
        "if",
        "elif",
        "else",
        "fi",
        "while",
        "until",
        "for",
        "do",
        "done",
        "case",
        "esac",
        "function",
        "exit",
        "return",
        "trap",
        "eval",
        "source",
        ".",
        "{",
        "}",
        "(",
        ")",
    }
)
ACTION_PIN = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
JOB_FIELD_INDENT = 4
ARTIFACT_RETENTION_DAYS = 30
REHEARSAL_ARTIFACT_RETENTION_DAYS = 5
ARTIFACT_RETENTION_EXPRESSION = (
    f"${{{{ github.event_name == 'release' && {ARTIFACT_RETENTION_DAYS} || {REHEARSAL_ARTIFACT_RETENTION_DAYS} }}}}"
)
REQUIRED_OCI_LABEL_OCCURRENCES = 2
RELEASE_BOOTSTRAP_SHA = "60996d9c30168e0f8e85b680295f147fdee87f61"
MPL_LICENSE_EXCEPTION_NAMES = frozenset(
    {
        "option-ext",
        "symphonia",
        "symphonia-adapter-libopus",
        "symphonia-bundle-flac",
        "symphonia-bundle-mp3",
        "symphonia-codec-aac",
        "symphonia-codec-alac",
        "symphonia-codec-pcm",
        "symphonia-codec-vorbis",
        "symphonia-common",
        "symphonia-core",
        "symphonia-format-isomp4",
        "symphonia-format-mkv",
        "symphonia-format-ogg",
        "symphonia-format-riff",
        "symphonia-metadata",
    }
)
AUDIO_MANYLINUX_IMAGE = (
    "quay.io/pypa/manylinux_2_28_x86_64@sha256:4dc41da7df20400310c80d162a2fe2d2c2f3d9734d8dec20f6b9843711618deb"
)
AUDIO_SOURCE_ASSERTION = 'test "$(git -c safe.directory="$GITHUB_WORKSPACE" rev-parse HEAD)" = "$RELEASE_SHA"'
PUBLISHING_LATCH = 'contains(fromJSON(\'["true", "automatic"]\'), vars.PUBLIC_RELEASE_PUBLISHING_ENABLED)'
TRUSTED_WRITE_CONDITION_TERMS = (
    "inputs.publish == true",
    PUBLISHING_LATCH,
    "github.event_name == 'release'",
    "github.event.action == 'published'",
    "github.event.release.draft == false",
    "github.event.release.prerelease == false",
    "github.ref == format('refs/tags/{0}', inputs.tag_name)",
    "github.ref_protected == true",
    "github.repository == 'superlinked/sie'",
    "github.sha == inputs.sha",
)
PUBLISHER_JOBS = (
    (".github/workflows/release.yml", "python-publish", "pypi", {"contents": "read", "id-token": "write"}),
    (".github/workflows/release.yml", "npm-publish", "npm", {"contents": "read", "id-token": "write"}),
    (".github/workflows/publish-audio.yml", "publish", "github-release", {"contents": "write"}),
    (".github/workflows/publish-native.yml", "publish", "github-release", {"contents": "write"}),
    (".github/workflows/publish-sbom.yml", "publish", "github-release", {"contents": "write"}),
    (".github/workflows/publish-docker.yml", "push-server", "ghcr", {"contents": "read", "packages": "write"}),
    (".github/workflows/publish-docker.yml", "push-service", "ghcr", {"contents": "read", "packages": "write"}),
    (".github/workflows/publish-docker.yml", "push-index", "ghcr", {"contents": "read", "packages": "write"}),
    (".github/workflows/publish-docker.yml", "alias", "ghcr", {"contents": "read", "packages": "write"}),
    (".github/workflows/publish-helm.yml", "publish", "helm", {"contents": "read", "packages": "write"}),
)
RELEASE_WORKFLOW = ".github/workflows/release.yml"
PUBLISH_DOCKER_WORKFLOW = ".github/workflows/publish-docker.yml"
PUBLISHER_ENV = {"RELEASE_VERSION", "RELEASE_TAG", "RELEASE_SHA", "PUBLIC_RELEASE_PUBLISHING_ENABLED"}
# GitHub pastes an expression into a script before the shell parses it, so only these validated values may appear.
SHELL_VALUES = {
    f"{context}.{name}" for context in ("inputs", "needs.prepare.outputs") for name in ("version", "sha", "tag_name")
} | {"github.run_id"}
STEP_ENV = PUBLISHER_ENV | {"GH_TOKEN", "IMAGE", "MISE_NO_CONFIG", "AUDIO_WHEEL_FILENAME"}
# Owner and repository names are not case-sensitive.
PUBLISHER_ACTIONS = {
    "./.github/actions/download-release-artifact",
    "actions/checkout",
    "actions/setup-node",
    "docker/login-action",
    "docker/setup-buildx-action",
    "jdx/mise-action",
    "pypa/gh-action-pypi-publish",
}
RELEASE_APP_JOBS = {"release-please", "release-pr-update"}
# Every job that may use an environment or write permission; no other job in any workflow may.
JOB_AUTHORITY: dict[tuple[str, str], tuple[str | None, list[str]]] = {
    **{
        (path, job): (environment, [name for name, access in permissions.items() if access == "write"])
        for path, job, environment, permissions in PUBLISHER_JOBS
    },
    (RELEASE_WORKFLOW, "release-please"): (
        "release-automation",
        ["permission-contents", "permission-pull-requests"],
    ),
    (RELEASE_WORKFLOW, "release-pr-update"): ("release-automation", ["permission-contents"]),
    (RELEASE_WORKFLOW, "docker"): (None, ["packages"]),
    (RELEASE_WORKFLOW, "helm"): (None, ["packages"]),
    (RELEASE_WORKFLOW, "audio"): (None, ["contents"]),
    (RELEASE_WORKFLOW, "native"): (None, ["contents"]),
    (RELEASE_WORKFLOW, "sbom"): (None, ["contents"]),
    (RELEASE_WORKFLOW, "recover"): (None, ["actions"]),
}
PUBLISH_GUARD = (
    'run: python3 tools/ci/release_guard.py publish --source-ref "$RELEASE_SHA"'
    ' --version "$RELEASE_VERSION" --tag-name "$RELEASE_TAG"'
)
PUBLIC_TREE_CHECK = "run: python3 tools/ci/check_public_tree.py"
CONTRACT_CHECK = (
    "run: mise exec --no-deps python uv github:rhysd/actionlint -- uv run --frozen --project ."
    " python tools/ci/check_release_contract.py"
)

CANDLE_PATHS = (
    "packages/sie_server_rust/Cargo.lock",
    "packages/sie_server_rust/Cargo.toml",
    "packages/sie_server_rust/Dockerfile",
    "packages/sie_server_rust/Dockerfile.candle",
    "packages/sie_server_rust/src/candle_backend.rs",
    "packages/sie_server_rust/src/candle_bert_flash.rs",
    "packages/sie_server_rust/src/candle_embedding.rs",
    "packages/sie_server_rust/src/candle_gte_rope.rs",
    "packages/sie_server_rust/src/candle_layers.rs",
    "packages/sie_server_rust/src/candle_modernbert.rs",
    "packages/sie_server_rust/src/candle_residency.rs",
    "packages/sie_server_rust/src/candle_rope.rs",
    "packages/sie_server_rust/src/candle_splade.rs",
    "packages/sie_server_rust/src/candle_xlm_roberta.rs",
    "packages/sie_server_rust/src/ipc.rs",
    "packages/sie_server_rust/src/ipc_types.rs",
    "packages/sie_server_rust/src/lib.rs",
    "packages/sie_server_rust/src/main.rs",
    "packages/sie_server_rust/src/native_backend.rs",
    "packages/sie_server_rust/src/observability/metrics.rs",
    "packages/sie_server_rust/src/observability/mod.rs",
    "packages/sie_server_rust/src/observability/propagation.rs",
    "packages/sie_server_rust/src/observability/resource.rs",
    "packages/sie_server_rust/src/observability/tracing.rs",
    "packages/sie_server_rust/src/observability/transport.rs",
    "packages/sie_server_rust/src/text_prep.rs",
    "packages/sie_server_rust/tests/candle_zip.rs",
    "packages/sie_server_rust/vendor/candle-cublaslt/Cargo.toml",
    "packages/sie_server_rust/vendor/candle-cublaslt/LICENSE-APACHE",
    "packages/sie_server_rust/vendor/candle-cublaslt/LICENSE-MIT",
    "packages/sie_server_rust/vendor/candle-cublaslt/README.md",
    "packages/sie_server_rust/vendor/candle-cublaslt/src/lib.rs",
    "packages/sie_server_rust/vendor/candle-gated-activation/Cargo.toml",
    "packages/sie_server_rust/vendor/candle-gated-activation/build.rs",
    "packages/sie_server_rust/vendor/candle-gated-activation/kernels/gated_activation.cu",
    "packages/sie_server_rust/vendor/candle-gated-activation/kernels/gelu_erf_gate.cu",
    "packages/sie_server_rust/vendor/candle-gated-activation/src/ffi.rs",
    "packages/sie_server_rust/vendor/candle-gated-activation/src/lib.rs",
    "packages/sie_server_rust/vendor/candle-layer-norm/Cargo.toml",
    "packages/sie_server_rust/vendor/candle-layer-norm/LICENSE",
    "packages/sie_server_rust/vendor/candle-layer-norm/LICENSE-APACHE",
    "packages/sie_server_rust/vendor/candle-layer-norm/LICENSE-MIT",
    "packages/sie_server_rust/vendor/candle-layer-norm/README.md",
    "packages/sie_server_rust/vendor/candle-layer-norm/build.rs",
    "packages/sie_server_rust/vendor/candle-layer-norm/kernels/ln.h",
    "packages/sie_server_rust/vendor/candle-layer-norm/kernels/ln_api.cu",
    "packages/sie_server_rust/vendor/candle-layer-norm/kernels/ln_fwd_kernels.cuh",
    "packages/sie_server_rust/vendor/candle-layer-norm/kernels/ln_kernel_traits.h",
    "packages/sie_server_rust/vendor/candle-layer-norm/kernels/ln_utils.cuh",
    "packages/sie_server_rust/vendor/candle-layer-norm/kernels/static_switch.h",
    "packages/sie_server_rust/vendor/candle-layer-norm/src/ffi.rs",
    "packages/sie_server_rust/vendor/candle-layer-norm/src/lib.rs",
    "packages/sie_server_rust/vendor/candle-rotary/Cargo.toml",
    "packages/sie_server_rust/vendor/candle-rotary/LICENSE-APACHE",
    "packages/sie_server_rust/vendor/candle-rotary/LICENSE-MIT",
    "packages/sie_server_rust/vendor/candle-rotary/README.md",
    "packages/sie_server_rust/vendor/candle-rotary/build.rs",
    "packages/sie_server_rust/vendor/candle-rotary/kernels/cuda_compat.h",
    "packages/sie_server_rust/vendor/candle-rotary/kernels/rotary.cu",
    "packages/sie_server_rust/vendor/candle-rotary/src/ffi.rs",
    "packages/sie_server_rust/vendor/candle-rotary/src/lib.rs",
    "packages/sie_server_rust/vendor/candle-rotary/tests/rotary_tests.rs",
    "packages/sie_server_rust/vendor/candle-splade-pool/Cargo.toml",
    "packages/sie_server_rust/vendor/candle-splade-pool/build.rs",
    "packages/sie_server_rust/vendor/candle-splade-pool/kernels/splade_pool.cu",
    "packages/sie_server_rust/vendor/candle-splade-pool/src/ffi.rs",
    "packages/sie_server_rust/vendor/candle-splade-pool/src/lib.rs",
)


def load_json(path: str) -> Any:
    return json.loads((ROOT / path).read_text())


def workflow_job_blocks(path: str) -> dict[str, str]:
    return job_blocks((ROOT / path).read_text())


def job_blocks(workflow: str) -> dict[str, str]:
    """Extract top-level job blocks without requiring a YAML dependency."""
    lines = workflow.splitlines()
    try:
        jobs_index = lines.index("jobs:")
    except ValueError:
        return {}
    starts: list[tuple[str, int]] = []
    for index, line in enumerate(lines[jobs_index + 1 :], start=jobs_index + 1):
        match = re.fullmatch(r"  ([A-Za-z0-9_-]+):", line)
        if match:
            starts.append((match.group(1), index))
    blocks: dict[str, str] = {}
    for offset, (name, start) in enumerate(starts):
        end = starts[offset + 1][1] if offset + 1 < len(starts) else len(lines)
        blocks[name] = "\n".join(lines[start:end])
    return blocks


def job_scalar(block: str, key: str) -> str | None:
    lines = block.splitlines()
    prefix = f"    {key}:"
    for index, line in enumerate(lines):
        if not line.startswith(prefix):
            continue
        value = line.removeprefix(prefix).strip()
        if value not in {">", ">-", "|", "|-"}:
            return value
        parts: list[str] = []
        for continuation in lines[index + 1 :]:
            if continuation and len(continuation) - len(continuation.lstrip()) <= JOB_FIELD_INDENT:
                break
            if continuation.strip():
                parts.append(continuation.strip())
        return " ".join(parts)
    return None


def job_permissions(block: str) -> dict[str, str]:
    lines = block.splitlines()
    for index, line in enumerate(lines):
        if line != "    permissions:":
            continue
        permissions: dict[str, str] = {}
        for continuation in lines[index + 1 :]:
            match = re.fullmatch(r"      ([A-Za-z0-9_-]+):\s*([^\s]+)", continuation)
            if not match:
                break
            permissions[match.group(1)] = match.group(2)
        return permissions
    return {}


def workflow_texts() -> dict[str, str]:
    """Read every workflow, including hidden files."""
    paths = sorted((ROOT / ".github/workflows").glob("*.y*ml"))
    return {path.relative_to(ROOT).as_posix(): path.read_text() for path in paths}


def workflow_entries(node: yaml.Node, key: str = "") -> list[tuple[str, str]]:
    """List every key and value as GitHub reads them; a nested value is listed as empty, then its content."""
    if isinstance(node, yaml.ScalarNode):
        return [(key, node.value)]
    entries = [(key, "")]
    if isinstance(node, yaml.MappingNode):
        names = [name.value if isinstance(name, yaml.ScalarNode) else None for name, _ in node.value]
        if None in names or "<<" in names or len(names) != len(set(names)):
            raise yaml.YAMLError("a mapping has a duplicate, merged or nested key")
        for name, value in node.value:
            entries += [("", name.value), *workflow_entries(value, name.value)]
    else:
        for value in node.value:
            entries += workflow_entries(value)
    return entries


def workflow_authority_errors(workflows: dict[str, str]) -> list[str]:
    """Allow environments, secrets and write permissions only in the jobs that need them."""
    errors: list[str] = []
    for path, text in workflows.items():
        blocks = job_blocks(text)
        try:
            if any(isinstance(event, yaml.AliasEvent) for event in yaml.parse(text, Loader=yaml.SafeLoader)):
                raise yaml.YAMLError("YAML aliases are not supported")
            root = yaml.compose(text, Loader=yaml.SafeLoader)
            workflow_entries(root)
            jobs = next(value for name, value in root.value if name.value == "jobs")
            scopes = {name.value: workflow_entries(value) for name, value in jobs.value}
            head = [(name, value) for name, value in root.value if name.value != "jobs"]
            scopes[""] = workflow_entries(yaml.MappingNode(root.tag, head))
        except (yaml.YAMLError, AttributeError, StopIteration, RecursionError) as error:
            errors.append(f"{path} is a workflow this check cannot read: {error}")
            continue
        keys = {name.value for name, _ in head}
        if Path(path).name.startswith("."):
            errors.append(f"{path} must not be a hidden file")
        if "permissions" not in keys:
            errors.append(f"{path} must set its default permissions")
        if path == RELEASE_WORKFLOW and "env" in keys:
            errors.append(f"{path} must not set variables for every job")
        lines = re.findall(r"^  ([^\s#].*)$", text.partition("\njobs:\n")[2], re.MULTILINE)
        if not blocks or lines != [f"{name}:" for name in blocks] or {*blocks, ""} != set(scopes):
            errors.append(f"{path} has a job this check cannot read")
        for name, entries in scopes.items():
            environment, writes = JOB_AUTHORITY.get((path, name), (None, []))
            # A name without an expression is only displayed.
            values = [value for field, value in entries if field != "name" or "${{" in value]
            secrets = set(re.findall(r"\bsecrets\b[^\s})]*", "\n".join(values), re.IGNORECASE))
            key = {"secrets.PUBLIC_RELEASE_APP_PRIVATE_KEY"}
            if (
                [value for field, value in entries if field == "environment"] != ([environment] if environment else [])
                or [field for field, value in entries if re.match(r"write\b", value)] != writes
                or secrets != (key if path == RELEASE_WORKFLOW and name in RELEASE_APP_JOBS else set())
            ):
                errors.append(f"{path}:{name or 'workflow'} uses an environment, secret or write permission not listed")
    return errors


def publisher_code_errors(name: str, text: str) -> list[str]:
    """Keep code and tool configuration outside the team-reviewed directories out of a publisher."""
    errors = []
    other = r"python[\d.]* (?!tools/(ci|mise_tasks)/)|mise (?!--no-config )|uvx? "
    if re.search(rf"(^\s*|run: | -- |[;&|(]\s*)({other})", text, re.MULTILINE):
        errors.append(f"{name} must run Python only as a script from tools/ci or tools/mise_tasks, without uv")
    mise = re.search(r"uses: jdx/mise-action@", text, re.IGNORECASE)
    if mise and ("MISE_NO_CONFIG: '1'" not in text or "install: false" not in text):
        errors.append(f"{name} must not read mise configuration from the checkout")
    if mise and not re.search(r"^\s+sha256: [0-9a-f]{64}$", text, re.MULTILINE):
        errors.append(f"{name} must check the mise binary against a pinned SHA-256")
    return errors


def release_job(path: str, job_name: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    try:
        workflow = yaml.safe_load((ROOT / path).read_text()) or {}
        return workflow, workflow["jobs"][job_name]
    except (yaml.YAMLError, KeyError, TypeError):
        return None


def release_job_errors(path: str, job_name: str, workflow: dict[str, Any], job: dict[str, Any]) -> list[str]:
    """Keep variables, working directories, containers and later checkouts from redirecting a release job."""
    errors = []
    defaults = ({}, {"run": {"shell": "bash"}})
    if "env" in workflow or workflow.get("defaults", {}) not in defaults or job.get("defaults", {}) not in defaults:
        errors.append(f"{path}:{job_name} must not inherit variables or a working directory")
    if "container" in job or "services" in job:
        errors.append(f"{path}:{job_name} must run directly on its runner")
    for step in job.get("steps") or []:
        if not isinstance(step, dict):
            errors.append(f"{path}:{job_name} has a step this check cannot read")
            continue
        if step.get("working-directory", "${{ runner.temp }}") != "${{ runner.temp }}":
            errors.append(f"{path}:{job_name} may change directory only to the runner's temporary directory")
        if not isinstance(step.get("env", {}), dict) or set(step.get("env") or {}) - STEP_ENV:
            errors.append(f"{path}:{job_name} may set only the listed release variables in a step")
        if "shell" in step or re.search(r"GITHUB_(ENV|PATH)", str(step.get("run", "")), re.IGNORECASE):
            errors.append(f"{path}:{job_name} must not choose a shell or change later steps' environment")
    return errors


def publisher_step_errors(path: str, job_name: str) -> list[str]:
    """Check out only the release commit, set only release variables, and keep values out of shell code."""
    found = release_job(path, job_name)
    if found is None:
        return [f"{path}:{job_name} is a publisher this check cannot read"]
    workflow, job = found
    errors = release_job_errors(path, job_name, workflow, job)
    steps = [step for step in job.get("steps") or [] if isinstance(step, dict)] or [{}]
    actions = [str(step.get("uses", "")).partition("@")[0].lower() for step in steps]
    sha = "${{ needs.prepare.outputs.sha }}" if path == RELEASE_WORKFLOW else "${{ inputs.sha }}"
    checkout = steps[0]
    if (
        set(checkout) != {"uses", "with"}
        or actions[0] != "actions/checkout"
        or {**checkout["with"], "fetch-depth": 1} != {"ref": sha, "persist-credentials": False, "fetch-depth": 1}
    ):
        errors.append(f"{path}:{job_name} must first check out exactly the release commit")
    if "actions/checkout" in actions[1:]:
        errors.append(f"{path}:{job_name} must check out only once")
    if {action for action in actions if action} - PUBLISHER_ACTIONS:
        errors.append(f"{path}:{job_name} may use only the listed actions")
    if any(re.search(r"\bgit\b", str(step.get("run", ""))) for step in steps):
        errors.append(f"{path}:{job_name} must not run git, which could replace the checked-out tree")
    if not isinstance(job.get("env", {}), dict) or set(job.get("env") or {}) - PUBLISHER_ENV:
        errors.append(f"{path}:{job_name} may set only the release identity for every step")
    for step, action in zip(steps, actions, strict=True):
        script = str(step.get("run", ""))
        values = re.findall(r"\$\{\{(.*?)\}\}", script, re.DOTALL)
        if script.count("${{") != len(values) or any(value.strip() not in SHELL_VALUES for value in values):
            errors.append(f"{path}:{job_name} must pass values other than the release identity to a shell through env")
        inputs, env = (value if isinstance(value, dict) else {} for value in (step.get("with"), step.get("env")))
        if action == "jdx/mise-action" and not re.fullmatch(r"[0-9a-f]{64}", str(inputs.get("sha256", ""))):
            errors.append(f"{path}:{job_name} must check each mise binary against a pinned SHA-256")
        if action == "jdx/mise-action" and (env.get("MISE_NO_CONFIG") != "1" or inputs.get("install") is not False):
            errors.append(f"{path}:{job_name} must not let any mise step read configuration from the checkout")
    return errors


def publisher_job_errors() -> list[str]:
    action = ".github/actions/download-release-artifact/action.yml"
    errors = publisher_code_errors(action, (ROOT / action).read_text())
    errors += publisher_code_errors("recover", workflow_job_blocks(RELEASE_WORKFLOW).get("recover", ""))
    errors += publisher_code_errors(
        f"{PUBLISH_DOCKER_WORKFLOW}:matrix", workflow_job_blocks(PUBLISH_DOCKER_WORKFLOW).get("matrix", "")
    )
    for path, job_name, environment, expected_permissions in PUBLISHER_JOBS:
        if not (ROOT / path).exists():
            errors.append(f"publisher workflow is missing: {path}")
            continue
        block = workflow_job_blocks(path).get(job_name, "")
        condition = job_scalar(block, "if") or ""
        terms = TRUSTED_WRITE_CONDITION_TERMS
        if path.endswith("/release.yml"):
            terms = tuple(
                term.replace("inputs.sha", "needs.prepare.outputs.sha").replace(
                    "inputs.tag_name", "needs.prepare.outputs.tag_name"
                )
                for term in terms
                if term != "inputs.publish == true"
            )
        missing = [term for term in terms if term not in condition]
        if missing:
            errors.append(f"{path}:{job_name} lacks write guards: {missing}")
        exact = set(terms)
        if path == RELEASE_WORKFLOW:
            exact |= {"needs.prepare.result == 'success'", "needs.artifacts-ready.result == 'success'"}
        if set(condition.split(" && ")) != exact or len(condition.split(" && ")) != len(exact):
            errors.append(f"{path}:{job_name} must run only under the exact publication condition")
        errors += publisher_step_errors(path, job_name)
        if job_scalar(block, "environment") != environment or job_permissions(block) != expected_permissions:
            errors.append(f"{path}:{job_name} environment/permissions mismatch")
        errors += publisher_code_errors(f"{path}:{job_name}", block)
        steps = re.split(r"^      - ", block.partition("    steps:\n")[2], flags=re.MULTILINE)[1:]
        checkout, guard = [*steps, "", ""][:2]
        if not checkout.startswith("uses: actions/checkout@") or not runs_unconditionally(
            f"      - {guard}", PUBLISH_GUARD
        ):
            errors.append(f"{path}:{job_name} lacks runtime tag/SHA verification")
    return errors


def python_matrices() -> tuple[tuple[str, ...], tuple[str, ...]]:
    names = tuple(distributions.manifests("python"))
    return names, names


def npm_matrix() -> tuple[str, ...]:
    return tuple(distributions.manifests("npm"))


def workflow_pin_errors() -> list[str]:
    errors: list[str] = []
    for path in sorted((ROOT / ".github").glob("workflows/*.yml")) + sorted(
        (ROOT / ".github").glob("actions/*/action.yml")
    ):
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            match = re.search(r"\buses:\s*([^\s#]+)", line)
            if not match or match.group(1).startswith("./"):
                continue
            if not ACTION_PIN.fullmatch(match.group(1)):
                errors.append(f"{path.relative_to(ROOT)}:{line_number}: action is not pinned by full SHA")
    return errors


def release_config_errors() -> list[str]:
    errors: list[str] = []
    manifest = load_json(".release-please-manifest.json")
    try:
        if set(manifest) != {"."} or stable_version(manifest["."], new=False) < stable_version(SEED_VERSION, new=False):
            errors.append("release-please manifest is below the public 0.7.3 seed")
    except (ValueError, TypeError):
        errors.append("release-please manifest must contain one stable root version")
    config = load_json("release-please-config.json")
    packages = config.get("packages", {})
    if set(packages) != {"."} or packages["."].get("release-type") != "simple":
        errors.append("release-please must define one simple root release")
        return errors
    for flag in ("bump-minor-pre-major", "bump-patch-for-minor-pre-major", "include-v-in-tag"):
        if packages["."].get(flag) is not True:
            errors.append(f"release-please must preserve {flag}")
    if config.get("bootstrap-sha") != RELEASE_BOOTSTRAP_SHA or "bootstrap-sha" in packages["."]:
        errors.append("release-please bootstrap-sha must be the exact public v0.7.3 commit")
    for override in ("release-as", "last-release-sha"):
        if override in config or override in packages["."]:
            errors.append(f"release-please must derive its native release boundary, not {override}")
    extra_paths = {item["path"] for item in packages["."]["extra-files"]}
    if extra_paths != EXTRA_VERSION_PATHS:
        errors.append("release-please extra-file version surface differs from the public contract")
    for path in extra_paths:
        if not (ROOT / path).is_file():
            errors.append(f"release-please extra file does not exist: {path}")
    if extra_paths & OPENAPI_VERSION_PATHS:
        errors.append("generated OpenAPI documents must be stamped, not rewritten by release-please")
    errors.extend(
        release_openapi_errors(
            workflow_job_blocks(".github/workflows/ci.yml").get("contracts", ""),
            set(release_openapi.OPENAPI_VERSION_SOURCES),
        )
    )
    return errors


def step_lines(block: str) -> list[str]:
    """Strip workflow lines, joining each folded `>-` scalar onto its key line."""
    lines: list[str] = []
    continuation: int | None = None
    for raw in block.splitlines():
        indent = len(raw) - len(raw.lstrip())
        if continuation is not None and raw.strip() and indent >= continuation:
            lines[-1] = f"{lines[-1]} {raw.strip()}"
            continue
        continuation = None
        line = raw.strip()
        if line.endswith(": >-"):
            continuation = indent + (4 if line.startswith("- ") else 2)
            line = line.removesuffix(" >-")
        lines.append(line)
    return lines


def exact_commands(
    lines: list[str], commands: tuple[tuple[str, re.Pattern[str]], ...]
) -> list[tuple[int, re.Match[str]]] | None:
    """Match each command on the only line that mentions it, requiring the commands in order."""
    found: list[tuple[int, re.Match[str]]] = []
    for marker, command in commands:
        indexes = [index for index, line in enumerate(lines) if marker in line]
        match = command.fullmatch(lines[indexes[0]]) if len(indexes) == 1 else None
        if match is None or (found and indexes[0] <= found[-1][0]):
            return None
        found.append((indexes[0], match))
    return found


def step_bounds(lines: list[str], index: int) -> tuple[int, int]:
    """Return the line range of the workflow step holding the given line."""
    start = next((position for position in range(index, -1, -1) if lines[position].startswith("- ")), 0)
    end = next((position for position in range(index + 1, len(lines)) if lines[position].startswith("- ")), len(lines))
    return start, end


def runs_unconditionally(block: str, command: str) -> bool:
    """Require one step that runs exactly this command and that nothing can skip or ignore."""
    lines = step_lines(block)
    if lines.count(command) + lines.count(f"- {command}") != 1:
        return False
    start, end = step_bounds(lines, next(index for index, line in enumerate(lines) if line.endswith(command)))
    return not any(re.match(r"(- )?[\"']?(if|continue-on-error|shell)\b", line) for line in lines[start:end])


def has_whole_step(block: str, step: str) -> bool:
    """Require the exact step, with no further keys after its last line."""
    before, found, after = block.partition(step.rstrip("\n"))
    return bool(found) and before.endswith("\n") and re.match(r"\n*(\Z|(?<=\n)      - )", after) is not None


def refresh_control_flow(lines: list[str], commands: list[tuple[int, re.Match[str]]]) -> list[str]:
    """Return the shell control-flow lines of every step that runs one of the commands."""
    steps = sorted({step_bounds(lines, index) for index, _ in commands})
    shell = [line for start, end in steps for line in lines[start:end]]
    return [line for line in shell if line.split(" ")[0].removesuffix(";") in SHELL_CONTROL_FLOW]


def release_openapi_errors(contracts: str, stamped: set[str]) -> list[str]:
    def documents(match: re.Match[str]) -> set[str]:
        return set(re.findall(r"[\w/]+/openapi\.json", match.group(1)))

    def ends_step(lines: list[str], index: int) -> bool:
        return index + 1 == len(lines) or not lines[index + 1] or lines[index + 1].startswith("- ")

    errors: list[str] = []
    if stamped != OPENAPI_VERSION_PATHS:
        errors.append("release OpenAPI version stamping differs from the public contract")
    contract_lines = step_lines(contracts)
    regenerated = exact_commands(contract_lines, CONTRACTS_OPENAPI_COMMANDS)
    if (
        regenerated is None
        or documents(regenerated[-1][1]) != OPENAPI_VERSION_PATHS
        or not all(ends_step(contract_lines, index) for index, _ in regenerated)
        or any(line.startswith("continue-on-error") for line in contract_lines)
    ):
        errors.append("CI / Contracts must regenerate and then diff exactly the stamped OpenAPI documents")
    return errors


def release_refresh_errors(blocks: dict[str, str]) -> list[str]:
    """Keep dependency tools and the release App token in separate jobs."""
    errors: list[str] = []
    locks = blocks.get("release-locks", "")
    if (
        not locks.rstrip("\n").endswith(RELEASE_LOCKS_STEP.rstrip("\n"))
        or job_scalar(locks, "needs") != "release-please"
        or job_scalar(locks, "if") != "needs.release-please.outputs.release_pr_base != ''"
        or "\n    outputs:\n      patch: ${{ steps.refresh.outputs.patch }}\n    steps:\n" not in locks
    ):
        errors.append("release-locks must refresh exactly the coupled locks and OpenAPI versions")
    if (
        any(item in locks for item in ("environment:", "secrets.", "token", ": write"))
        or job_permissions(locks) != {"contents": "read"}
        or "persist-credentials: false" not in locks
    ):
        errors.append("release-locks runs dependency tools and must hold no credentials")
    if blocks.get("release-pr-update", "").rstrip("\n") != RELEASE_PR_UPDATE_JOB.rstrip("\n"):
        errors.append("release-pr-update must only commit the refreshed release version, and run no repository code")
    if re.search(r"\bmise\b|\b(uv|pnpm|npm|cargo) ", blocks.get("release-please", "")):
        errors.append("release-please holds the release App token and must not run dependency tools")
    return errors


def _license_policy_errors(policy: object) -> list[str]:
    if not isinstance(policy, dict) or not isinstance(policy.get("licenses"), dict):
        return ["cargo-deny license policy is malformed"]
    licenses = policy["licenses"]
    allow = licenses.get("allow")
    exceptions = licenses.get("exceptions")
    if not isinstance(allow, list) or not isinstance(exceptions, list):
        return ["cargo-deny license allowlists are malformed"]

    errors: list[str] = []
    if "MPL-2.0" in allow:
        errors.append("MPL-2.0 must not be globally allowed")
    option_ext = [entry for entry in exceptions if isinstance(entry, dict) and entry.get("name") == "option-ext"]
    expected_option_ext = {"name": "option-ext", "version": "=0.2.0", "allow": ["MPL-2.0"]}
    if option_ext != [expected_option_ext]:
        errors.append("option-ext MPL-2.0 allowance must be confined to exact version 0.2.0")
    mpl_names = {
        entry.get("name")
        for entry in exceptions
        if isinstance(entry, dict) and isinstance(entry.get("allow"), list) and "MPL-2.0" in entry["allow"]
    }
    if mpl_names != MPL_LICENSE_EXCEPTION_NAMES:
        errors.append("cargo-deny MPL-2.0 exception surface differs from the reviewed crate set")
    return errors


def license_policy_errors() -> list[str]:
    return _license_policy_errors(tomllib.loads((ROOT / "deny.toml").read_text()))


QUEUE_SCHEMA_DIAGNOSTIC = (
    r'^unexpected key "queue" for "concurrency" section\. '
    r'expected one of "cancel-in-progress", "group"$'
)


RELEASE_QUEUE_GROUP = (
    "${{ github.event_name == 'push' && format('public-release-push-{0}', github.run_id) || 'public-release-main' }}"
)
RELEASE_AUTHORING_CONCURRENCY = (
    "    concurrency:\n"
    "      group: public-release-authoring\n"
    "      cancel-in-progress: ${{ github.event_name == 'push' }}\n"
)
RELEASE_AUTHORING_FRESHNESS_STEP = """\
      - name: Refuse a run whose push is no longer the newest on main
        run: |
          set -euo pipefail
          main_sha="$(git ls-remote "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY.git" refs/heads/main | cut -f1)"
          [[ "$main_sha" =~ ^[0-9a-f]{40}$ ]]
          if [ "$main_sha" != "$GITHUB_SHA" ]; then
            echo "::error::$GITHUB_SHA is behind main ($main_sha); approve or rerun the newest push run."
            exit 1
          fi
"""
RELEASE_MAIN_ANCESTRY_STEP = """\
      - name: Refuse a release whose commit is not on main before running its code
        env:
          GH_TOKEN: ${{ github.token }}
        run: |
          set -euo pipefail
          main_sha="$(git ls-remote "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY.git" refs/heads/main | cut -f1)"
          [[ "$main_sha" =~ ^[0-9a-f]{40}$ ]]
          status="$(gh api "repos/$GITHUB_REPOSITORY/compare/$main_sha...$GITHUB_SHA" --jq .status)"
          if [ "$status" != identical ] && [ "$status" != behind ]; then
            echo "::error::$GITHUB_SHA is not on main ($main_sha): $status"
            exit 1
          fi
"""
RELEASE_LOCKS_STEP = """\
      - id: refresh
        name: Refresh coupled locks and OpenAPI versions
        run: |
          set -euo pipefail
          mise exec -- uv lock --project .
          mise exec -- pnpm install --lockfile-only
          mise exec -- pnpm --filter @superlinked/sie-sdk install --frozen-lockfile --ignore-scripts
          mise exec -- pnpm --dir packages/sie_ts_sdk exec biome format --write package.json
          mise exec -- cargo metadata --format-version 1 > /dev/null
          mise exec -- python -I tools/ci/release_openapi.py
          git diff -- uv.lock pnpm-lock.yaml Cargo.lock packages/sie_ts_sdk/package.json \\
            packages/sie_server/openapi.json packages/sie_gateway/openapi.json > "$RUNNER_TEMP/refresh.patch"
          patch="$(gzip -9n < "$RUNNER_TEMP/refresh.patch" | base64 -w0)"
          if [ "${#patch}" -gt 100000 ]; then
            echo "::error::The refresh is too large (${#patch} bytes); refresh the locks in an ordinary PR first."
            exit 1
          fi
          echo "patch=$patch" >> "$GITHUB_OUTPUT"
"""
RELEASE_PR_UPDATE_STEP = """\
      - id: push
        name: Commit only the refreshed files to the release PR
        env:
          BASE_SHA: ${{ needs.release-please.outputs.release_pr_base }}
          PATCH: ${{ needs.release-locks.outputs.patch }}
        run: |
          set -euo pipefail
          branch=release-please--branches--main
          current="$(git ls-remote origin "refs/heads/$branch" | cut -f1)"
          if [ "$current" != "$BASE_SHA" ]; then
            echo "::notice::The release PR has changed since this run read it; leaving it unchanged."
            exit 0
          fi
          base64 -d <<<"$PATCH" | gzip -d > "$RUNNER_TEMP/refresh.patch"
          if [ -s "$RUNNER_TEMP/refresh.patch" ]; then
            git apply --index "$RUNNER_TEMP/refresh.patch"
            git diff --cached --quiet -- . ':!uv.lock' ':!pnpm-lock.yaml' ':!Cargo.lock' \\
              ':!packages/sie_ts_sdk/package.json' \\
              ':!packages/sie_server/openapi.json' ':!packages/sie_gateway/openapi.json'
            test -z "$(git diff --cached --summary)"
            previous="$(git cat-file blob HEAD^:.release-please-manifest.json | jq -er '."."')"
            version="$(git cat-file blob HEAD:.release-please-manifest.json | jq -er '."."')"
            [[ "$previous $version" =~ ^[0-9]+\\.[0-9]+\\.[0-9]+\\ [0-9]+\\.[0-9]+\\.[0-9]+$ ]]
            for file in uv.lock pnpm-lock.yaml Cargo.lock packages/sie_ts_sdk/package.json \\
              packages/sie_server/openapi.json packages/sie_gateway/openapi.json; do
              git cat-file blob "HEAD:$file" > "$RUNNER_TEMP/before"
              git cat-file blob ":$file" > "$RUNNER_TEMP/after"
              if [ "$file" = packages/sie_ts_sdk/package.json ]; then
                # Only the layout may change. Some jq versions stop at a NUL byte, so refuse one first.
                tr -d '\\0' < "$RUNNER_TEMP/after" > "$RUNNER_TEMP/actual"
                cmp "$RUNNER_TEMP/actual" "$RUNNER_TEMP/after"
                jq -c --stream . "$RUNNER_TEMP/before" > "$RUNNER_TEMP/expected"
                jq -c --stream . "$RUNNER_TEMP/after" > "$RUNNER_TEMP/actual"
              else
                # Exactly the version of the API documents and of SIE's packages must change.
                # sie-placement and sie-telemetry have versions of their own.
                sed -E -e '/^name = "sie-(placement|telemetry)"$/b' \\
                  -e "/^name = \\"sie-/{n;s/^version = \\"${previous//./[.]}\\"\\$/version = \\"$version\\"/;}" \\
                  -e "s/^    \\"version\\": \\"${previous//./[.]}\\"/    \\"version\\": \\"$version\\"/" \\
                  "$RUNNER_TEMP/before" > "$RUNNER_TEMP/expected"
                cp "$RUNNER_TEMP/after" "$RUNNER_TEMP/actual"
              fi
              if ! cmp -s "$RUNNER_TEMP/expected" "$RUNNER_TEMP/actual"; then
                echo "::error::$file must change in exactly the release version; refresh it in an ordinary PR first."
                exit 1
              fi
            done
            git config user.name github-actions[bot]
            git config user.email 41898282+github-actions[bot]@users.noreply.github.com
            git commit -m 'chore: refresh release locks and OpenAPI versions'
            git push --force-with-lease="refs/heads/$branch:$BASE_SHA" origin "HEAD:refs/heads/$branch"
          fi
          echo "sha=$(git rev-parse HEAD)" >> "$GITHUB_OUTPUT"
"""
RELEASE_PR_UPDATE_JOB = (
    """\
  release-pr-update:
    # This job holds the App token, so it treats the patch as data and runs no repository code.
    needs: [release-please, release-locks]
    runs-on: ubuntu-24.04
    timeout-minutes: 10
    environment: release-automation
    permissions:
      contents: read
    outputs:
      release_pr_head: ${{ steps.release-pr-head.outputs.sha }}
    steps:
      - id: app-token
        uses: actions/create-github-app-token@fee1f7d63c2ff003460e3d139729b119787bc349 # v2
        with:
          app-id: ${{ vars.PUBLIC_RELEASE_APP_ID }}
          private-key: ${{ secrets.PUBLIC_RELEASE_APP_PRIVATE_KEY }}
          owner: ${{ github.repository_owner }}
          repositories: ${{ github.event.repository.name }}
          permission-contents: write
          permission-pull-requests: read
      - uses: actions/checkout@93cb6efe18208431cddfb8368fd83d5badbf9bfd # v5
        with:
          ref: ${{ needs.release-please.outputs.release_pr_base }}
          fetch-depth: 2
          token: ${{ steps.app-token.outputs.token }}
"""
    + RELEASE_PR_UPDATE_STEP
    + """\
      - id: release-pr-head
        name: Verify the release PR final head after the App-authored push
        if: steps.push.outputs.sha != ''
        env:
          GH_TOKEN: ${{ steps.app-token.outputs.token }}
          expected_sha: ${{ steps.push.outputs.sha }}
          pr_number: ${{ needs.release-please.outputs.release_pr_number }}
        run: |
          set -euo pipefail
          remote_sha=""
          for _ in 1 2 3 4 5 6; do
            remote_sha="$(gh api "repos/$GITHUB_REPOSITORY/pulls/$pr_number" --jq .head.sha)"
            if [ "$remote_sha" = "$expected_sha" ]; then
              break
            fi
            sleep 2
          done
          test "$remote_sha" = "$expected_sha"
          echo "sha=$expected_sha" >> "$GITHUB_OUTPUT"
"""
)
RELEASE_PR_HOLD_STEP = """\
      - id: release-pr
        name: Leave an approved release PR unchanged unless its version may change
        env:
          GH_TOKEN: ${{ steps.app-token.outputs.token }}
        run: |
          set -euo pipefail
          approved="$(gh pr list --repo "$GITHUB_REPOSITORY" --state open \\
            --base main --head release-please--branches--main --json isCrossRepository,reviewDecision \\
            --jq 'any(.[]; (.isCrossRepository | not) and .reviewDecision == "APPROVED")')"
          [[ "$approved" == true || "$approved" == false ]]
          if [ "$approved" = true ]; then
            git fetch --quiet origin refs/heads/release-please--branches--main
            base="$(git merge-base HEAD FETCH_HEAD)"
            landed="$(git rev-list "$base..HEAD")"
            # release-please also reads commit overrides from the body of a merged PR.
            for sha in $landed; do
              git log -1 --format=%B "$sha"
              gh api "repos/$GITHUB_REPOSITORY/commits/$sha/pulls" --jq '.[].body // empty'
            done > "$RUNNER_TEMP/landed"
            # From 1.0.0 on, a feature raises the minor version.
            major="$(jq -er '."." | split(".")[0]' .release-please-manifest.json)"
            if { [ "$major" != 0 ] && grep -Eiq '^[[:space:]]*feat(ure)?(\\([^)]*\\))?:' "$RUNNER_TEMP/landed"; } ||
              grep -Eq '^[[:space:]]*[^[:space:]():!]+(\\([^)]*\\))?!:|BREAKING[ -]CHANGE' "$RUNNER_TEMP/landed" ||
              grep -Eiq '^[[:space:]]*release-as|BEGIN_(COMMIT_OVERRIDE|NESTED_COMMIT)' "$RUNNER_TEMP/landed"; then
              echo "::notice::Refreshing the approved release PR, because a landed change can set its version."
              approved=false
            fi
          fi
          echo "hold=$approved" >> "$GITHUB_OUTPUT"
"""


def release_queue_errors(top: str, ci: str) -> list[str]:
    errors = []
    concurrency = top.partition("concurrency:\n")[2].partition("\njobs:")[0]
    if re.findall(r"^  group: (.+)$", concurrency, re.MULTILINE) != [RELEASE_QUEUE_GROUP]:
        errors.append("each push run needs its own group so an approval wait cannot hold the publication queue")
    if re.findall(r"^  queue: (.+)$", concurrency, re.MULTILINE) != ["max"]:
        errors.append("release concurrency must preserve all pending runs with queue: max")
    if re.findall(r"^  cancel-in-progress: (.+)$", concurrency, re.MULTILINE) != ["false"]:
        errors.append("release concurrency must not cancel original publication runs")
    if re.findall(r"-ignore '([^']*)'", ci) != [QUEUE_SCHEMA_DIAGNOSTIC]:
        errors.append("actionlint may ignore only the exact unsupported concurrency.queue diagnostic")
    return errors


def release_authoring_concurrency_errors(blocks: dict[str, str]) -> list[str]:
    errors = []
    authoring = blocks.get("release-please", "")
    mappings = re.findall(r"^    concurrency:\n(?:      .*(?:\n|\Z))*", authoring, re.MULTILINE)
    if mappings != [RELEASE_AUTHORING_CONCURRENCY]:
        errors.append("a newer push must replace an older release-please job through its own concurrency group")
    steps = authoring.partition("    steps:\n")[2]
    if not steps.startswith(RELEASE_AUTHORING_FRESHNESS_STEP) or not has_whole_step(
        authoring, RELEASE_AUTHORING_FRESHNESS_STEP
    ):
        errors.append("release-please must refuse a push that is behind main before using any credentials")
    others = [name for name, block in blocks.items() if name != "release-please" and "concurrency:" in block]
    if others:
        errors.append(f"job-level concurrency could cancel or displace release work: {others}")
    return errors


def artifact_retention_errors(name: str, text: str) -> list[str]:
    errors = []
    for retention in re.findall(r"^\s*retention-days:\s*([^\n]*)$", text, re.MULTILINE):
        retention = re.split(r"[ \t]+#", retention, maxsplit=1)[0].strip()
        if retention == ARTIFACT_RETENTION_EXPRESSION:
            continue
        if retention.isdecimal() and int(retention) >= ARTIFACT_RETENTION_DAYS:
            continue
        errors.append(f"{name} must retain published-release retry artifacts for at least 30 days")
    return errors


def release_step_errors(name: str, text: str) -> list[str]:
    errors = []
    caches = re.findall(r"uses: jdx/mise-action@.*\n        with:\n(?:          .*\n)*?          cache: (.*)\n", text)
    builder = name.startswith("release-")
    allowed = {"false", "${{ github.event_name != 'release' }}"} if builder else {"false"}
    if len(caches) != text.count("uses: jdx/mise-action@") or not set(caches) <= allowed:
        errors.append(f"{name} must not restore shared tool caches for a release")
    if re.search(r"\bcontinue-on-error\b", text):
        errors.append(f"{name} must not ignore a failed step or job")
    if name == "release.yml" and re.search(r"^\s*(- )?[\"']?(defaults|shell)\b", text, re.MULTILINE):
        errors.append(f"{name} must run its checks in the default shell")
    return errors


def release_workflow_errors() -> list[str]:
    errors: list[str] = []
    top = (ROOT / ".github/workflows/release.yml").read_text()
    for family in ("python", "npm", "audio", "docker", "helm", "native", "sbom"):
        if f"uses: ./.github/workflows/release-{family}.yml" not in top:
            errors.append(f"top-level release does not call {family} directly")
    for family in ("python", "npm", "docker", "helm", "audio", "native", "sbom"):
        text = (ROOT / f".github/workflows/release-{family}.yml").read_text()
        if "id-token:" in text or "environment:" in text or ": write" in text or "  publish:" in text:
            errors.append(f"{family} reusable must only build and test")
        if family in ("python", "npm") and (
            f"distributions.py build {family}" not in text or "inputs.source_ref" not in text
        ):
            errors.append(f"{family} reusable lacks exact-source distribution checks")
    paths = set((ROOT / ".github/workflows").glob("release*.yml")) | set(
        (ROOT / ".github/workflows").glob("publish-*.yml")
    )
    for path in sorted(paths):
        text = path.read_text()
        for token_name in ("PYPI_TOKEN", "NPM_TOKEN", "NODE_AUTH_TOKEN"):
            if token_name in text:
                errors.append(f"{path.name} references forbidden publication token {token_name}")
        errors.extend(artifact_retention_errors(path.name, text))
        errors.extend(release_step_errors(path.name, text))
        if path.name not in {"release.yml", "release-candidate.yml"} and "workflow_dispatch" in text:
            errors.append(f"{path.name} must not expose a separate recovery writer")
    blocks = workflow_job_blocks(".github/workflows/release.yml")
    prepare = blocks.get("prepare", "")
    if (
        not runs_unconditionally(prepare, "run: python3 tools/ci/release_guard.py prepare")
        or "ref: ${{ github.sha }}" not in prepare
    ):
        errors.append("publication must prepare the exact published tag event")
    found = release_job(RELEASE_WORKFLOW, "prepare")
    if (
        found is None
        or "env" in found[1]
        or found[1].get("runs-on") != "ubuntu-24.04"
        or release_job_errors(RELEASE_WORKFLOW, "prepare", *found)
    ):
        errors.append("prepare must run on a hosted runner without variables for every step")
    if not prepare.partition("    steps:\n")[2].startswith(RELEASE_MAIN_ANCESTRY_STEP) or not has_whole_step(
        prepare, RELEASE_MAIN_ANCESTRY_STEP
    ):
        errors.append("prepare must refuse a commit outside main before it checks out or runs any of its code")
    for family in (
        "python",
        "npm",
        "docker-build",
        "helm-build",
        "audio-build",
        "native-build",
        "sbom-build",
        "docker",
        "helm",
        "audio",
        "native",
        "sbom",
        "python-publish",
        "npm-publish",
    ):
        if "needs.prepare" not in blocks.get(family, "") or "needs.release-please" in blocks.get(family, ""):
            errors.append(f"{family} must consume the published-release prepare identity")
    barrier = blocks.get("artifacts-ready", "")
    if (
        job_scalar(barrier, "needs")
        != "[prepare, python, npm, docker-build, helm-build, audio-build, native-build, sbom-build]"
        or "always()" not in barrier
        or 'job["result"] != "success"' not in barrier
        or "raise SystemExit" not in barrier
    ):
        errors.append("every artifact family must succeed before the publication barrier opens")
    for family in ("python-publish", "npm-publish", "docker", "helm", "audio", "native", "sbom"):
        block = blocks.get(family, "")
        if "artifacts-ready" not in (
            job_scalar(block, "needs") or ""
        ) or "needs.artifacts-ready.result == 'success'" not in (job_scalar(block, "if") or ""):
            errors.append(f"{family} must wait for the complete tested artifact set")
    for family in ("docker", "helm", "audio", "native", "sbom"):
        if f"uses: ./.github/workflows/publish-{family}.yml" not in blocks.get(family, ""):
            errors.append(f"{family} must publish retained archives through its guarded publisher")
    for family in ("helm", "native"):
        if job_scalar(blocks.get(family, ""), "needs") != "[prepare, artifacts-ready, docker]":
            errors.append(f"{family} publication must follow verified versioned images")
    candidate = (ROOT / ".github/workflows/release-candidate.yml").read_text()
    if any(
        item in candidate
        for item in (": write", "environment:", "id-token:", "uses: ./.github/workflows/publish-", "secrets.")
    ):
        errors.append("release candidate rehearsal must be read-only and unable to publish")
    errors.extend(release_queue_errors(top, (ROOT / ".github/workflows/ci.yml").read_text()))
    errors.extend(release_authoring_concurrency_errors(blocks))
    errors.extend(release_refresh_errors(blocks))
    recover = blocks.get("recover", "")
    if "release_recovery" not in recover or "id-token:" in recover or "publish-" in recover:
        errors.append("manual recovery must only rerun the original jobs")
    complete = blocks.get("complete", "")
    if "always()" not in complete or 'job["result"] != "success"' not in complete:
        errors.append("release completion must reject every non-success result")
    if (
        job_scalar(complete, "needs")
        != "[prepare, artifacts-ready, python-publish, npm-publish, docker, helm, audio, native, sbom]"
    ):
        errors.append("release completion must include every artifact family")
    if (ROOT / ".github/workflows/repair-audio-asset.yml").exists():
        errors.append("obsolete audio repair workflow must be removed")
    npm = blocks.get("npm-publish", "")
    for term in ("runs-on: ubuntu-24.04", "node-version: '24.12.0'", "npm@11.6.2"):
        if term not in npm:
            errors.append(f"npm trusted publication is missing {term}")
    return errors


def policy_job_errors(ci: str) -> list[str]:
    """Keep the tree and release contract checks in required CI, where nothing can skip or ignore them."""
    policy = job_blocks(ci).get("policy", "")
    steps = re.split(r"^      - ", policy.partition("    steps:\n")[2], flags=re.MULTILINE)[1:]
    first = "".join(f"      - {step}" for step in steps[1:2])
    if (
        not runs_unconditionally(first, PUBLIC_TREE_CHECK)
        or not runs_unconditionally(policy, CONTRACT_CHECK)
        or re.search(r"^    [\"']?(if|needs|continue-on-error|defaults|env)\b", policy, re.MULTILINE)
        or re.search(r"^[\"']?defaults\b", ci, re.MULTILINE)
    ):
        return ["required CI must run the tree check right after checkout, and then the release contract check"]
    return []


def release_automation_gate_errors(condition: str) -> list[str]:
    gate = "vars.PUBLIC_RELEASE_AUTOMATION_ENABLED == 'true'"
    if condition.count(gate) != 1 or condition.count("PUBLIC_RELEASE_AUTOMATION_ENABLED") != 1 or "||" in condition:
        return ["release-please authoring must use one exact default-off activation gate"]
    return []


def release_app_errors() -> list[str]:
    errors: list[str] = []
    path = ".github/workflows/release.yml"
    text = (ROOT / path).read_text()
    block = workflow_job_blocks(path).get("release-please", "")
    if job_scalar(block, "environment") != "release-automation":
        errors.append("release-please must use the protected release-automation environment")
    if job_permissions(block) != {"contents": "read"}:
        errors.append("release-please GITHUB_TOKEN permissions must remain read-only")
    release_condition = job_scalar(block, "if") or ""
    errors.extend(release_automation_gate_errors(release_condition))
    for term in (
        "github.event_name == 'push'",
        "github.ref == 'refs/heads/main'",
        "github.ref_protected == true",
        "github.repository == 'superlinked/sie'",
    ):
        if term not in release_condition:
            errors.append(f"release-please is missing trusted context condition: {term}")
    required = (
        "actions/create-github-app-token@fee1f7d63c2ff003460e3d139729b119787bc349",
        "vars.PUBLIC_RELEASE_APP_ID",
        "secrets.PUBLIC_RELEASE_APP_PRIVATE_KEY",
        "permission-contents: write",
        "permission-pull-requests: write",
        "token: ${{ steps.app-token.outputs.token }}",
        "git push --force-with-lease=",
        "Verify the release PR final head after the App-authored push",
        'gh api "repos/$GITHUB_REPOSITORY/pulls/$pr_number" --jq .head.sha',
        'test "$remote_sha" = "$expected_sha"',
        "release_pr_head: ${{ steps.release-pr-head.outputs.sha }}",
    )
    missing = [item for item in required if item not in text]
    if missing:
        errors.append(f"public release GitHub App exact-head handoff is incomplete: {missing}")
    forbidden = ("secrets.GITHUB_TOKEN", "token: ${{ github.token }}")
    authoring = block + workflow_job_blocks(path).get("release-pr-update", "")
    leaked = [item for item in forbidden if item in authoring]
    if leaked:
        errors.append(f"release-please or lock pushes fall back to GITHUB_TOKEN: {leaked}")
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    if "  pull_request:" not in ci:
        errors.append("App-authored release PR changes do not trigger public pull-request CI")
    if (
        "release_guard.py seed" not in block
        or "googleapis/release-please-action@45996ed1f6d02564a971a2fa1b5860e934307cf7" not in block
        or "skip-github-release: ${{ steps.seed.outputs.at_seed }}" not in block
    ):
        errors.append("stock release-please must preflight the genuine 0.7.3 seed")
    if (
        not has_whole_step(block, RELEASE_PR_HOLD_STEP)
        or RELEASE_PR_HOLD_STEP not in block.partition("        uses: googleapis/release-please-action@")[0]
        or "skip-github-pull-request: ${{ steps.release-pr.outputs.hold }}" not in block
    ):
        errors.append("release-please must leave an approved release PR unchanged unless its version may change")
    return errors


def audio_release_contract() -> tuple[str, str, str]:
    source = (ROOT / "packages/sie_audio_prep/build_wheel.py").read_text()
    constants: dict[str, str] = {}
    for name, prefix, value in re.findall(r'^([A-Z_]+) = (f?)"([^"\\]*)"(?:  #.*)?$', source, re.MULTILINE):
        constants[name] = (
            re.sub(r"\{(\w+)\}", lambda field: constants.get(field[1], field[0]), value) if prefix else value
        )
    for name in ("AUDIO_PREP_VERSION", "AUDIO_WHEEL_COMPATIBILITY", "AUDIO_WHEEL_FILENAME"):
        if name not in constants:
            raise ValueError(f"build_wheel.py must assign {name} one plain double-quoted string")
    version = constants["AUDIO_PREP_VERSION"]
    filename = constants["AUDIO_WHEEL_FILENAME"]
    url = f"https://github.com/superlinked/sie/releases/download/v{version}/{filename}"
    return version, filename, url


def default_run_shell(block: str, indent: int) -> str | None:
    """Read defaults.run.shell from block mappings; unsupported forms fail closed."""
    lines = block.splitlines()
    for key in ("defaults", "run", "shell"):
        prefix = f"{' ' * indent}{key}:"
        found = [index for index, line in enumerate(lines) if line.startswith(prefix)]
        if not found:
            return None
        if len(found) != 1:
            return ""
        start = found[0]
        value = lines[start].removeprefix(prefix).strip()
        if key == "shell":
            return value
        if value:
            return ""
        end = next(
            (
                index
                for index in range(start + 1, len(lines))
                if lines[index].strip()
                and not lines[index].lstrip().startswith("#")
                and len(lines[index]) - len(lines[index].lstrip()) <= indent
            ),
            len(lines),
        )
        lines = lines[start + 1 : end]
        indent += 2
    return None


def audio_checkout_errors(build: str, workflow: str) -> list[str]:
    """Require the container's exact-source check to trust only its current workspace."""
    lines = step_lines(build)
    assertion = exact_commands(lines, (("rev-parse", re.compile(re.escape(AUDIO_SOURCE_ASSERTION))),))
    shell = default_run_shell(build, JOB_FIELD_INDENT)
    if shell is None:
        shell = default_run_shell(workflow, 0)
    if assertion is not None:
        start, end = step_bounds(lines, assertion[0][0])
        active = [line.removeprefix("- ") for line in lines[start:end]]
        if (
            shell == "bash"
            and "set -euo pipefail" in active
            and job_scalar(build, "if") is None
            and job_scalar(build, "continue-on-error") is None
            and not any(line.startswith(("if:", "continue-on-error:", "shell:", "set +")) for line in active)
            and not refresh_control_flow(lines, assertion)
            and build.count("safe.directory") == 1
        ):
            return []
    return ["native audio source check must compare the exact SHA with command-scoped workspace Git trust"]


def audio_release_errors() -> list[str]:
    errors: list[str] = []
    version, filename, url = audio_release_contract()
    expected_filename = f"sie_audio_prep-{version}-cp312-abi3-manylinux_2_28_x86_64.whl"
    if filename != expected_filename:
        errors.append(f"native audio asset filename changed unexpectedly: {filename}")
    mise_config = tomllib.loads((ROOT / "mise.toml").read_text())
    mise_tools = mise_config.get("tools", {})
    if mise_tools.get("zig") != "0.13.0":
        errors.append("native audio release must pin Zig 0.13.0")
    rust = mise_tools.get("rust", {})
    if not isinstance(rust, dict) or rust.get("version") != "1.98.1":
        errors.append("native audio release must use the repository Rust 1.98.1 pin")
    workflow = (ROOT / ".github/workflows/release-audio.yml").read_text()
    errors.extend(
        audio_checkout_errors(workflow_job_blocks(".github/workflows/release-audio.yml").get("build", ""), workflow)
    )
    workflow += (ROOT / ".github/workflows/publish-audio.yml").read_text()
    required = (
        "ref: ${{ inputs.sha }}",
        AUDIO_MANYLINUX_IMAGE,
        "version: 2026.7.11",
        "mise --no-config install python@3.12.12 uv@0.5.31 zig@0.13.0 rust@1.98.1",
        "rust@1.98.1 -- rustc --version",
        "rust@1.98.1 -- cargo --version",
        "python tools/ci/build_audio_prep_release_asset.py --out dist",
        expected_filename.replace(version, "$RELEASE_VERSION"),
        "tools/ci/upload_audio_prep_release_asset.bash",
        "environment: github-release",
    )
    missing = [item for item in required if item not in workflow]
    if missing:
        errors.append(f"native audio release workflow is incomplete: {missing}")
    if not (ROOT / "tools/ci/build_audio_prep_release_asset.py").is_file():
        errors.append("native audio release asset builder is missing")
    uploader_path = ROOT / "tools/ci/upload_native_release_asset.bash"
    uploader = ""
    if not uploader_path.is_file():
        errors.append("native audio immutable release uploader is missing")
    else:
        uploader = uploader_path.read_text()
        for item in ("gh release upload", "sha256sum", "browser_download_url", "identical"):
            if item not in uploader:
                errors.append(f"native audio uploader is missing immutable check: {item}")
        if "--clobber" in uploader:
            errors.append("native audio uploader must never clobber a versioned asset")
    top = (ROOT / ".github/workflows/release.yml").read_text()
    if "uses: ./.github/workflows/release-audio.yml" not in top or "contents: write" not in workflow:
        errors.append("top-level release does not fan out the native audio asset writer")
    expected_url_fragment = (
        "https://github.com/$GITHUB_REPOSITORY/releases/download/$RELEASE_TAG/$RELEASE_ASSET_FILENAME"
    )
    if expected_url_fragment not in uploader:
        errors.append(f"native audio workflow does not verify browser URL contract {url}")
    return errors


def candle_source_errors() -> list[str]:
    errors: list[str] = []
    root = ROOT / "packages/sie_server_rust"
    if (ROOT / ".git").exists():
        listed = subprocess.run(
            [
                "/usr/bin/git",
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                "packages/sie_server_rust",
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        actual = {item.decode() for item in listed.stdout.split(b"\0") if item}
    else:
        actual = {
            str(path.relative_to(ROOT))
            for path in root.rglob("*")
            if path.is_file() and "target" not in path.relative_to(root).parts
        }
    expected = set(CANDLE_PATHS)
    if actual != expected:
        errors.append(
            f"Candle source closure differs from the reviewed {len(expected)}-path allowlist: "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )
        return errors
    for relative in sorted(expected):
        path = ROOT / relative
        if path.is_symlink():
            errors.append(f"Candle source closure must not contain symlinks: {relative}")
        try:
            path.read_text()
        except UnicodeDecodeError:
            errors.append(f"Candle source closure contains non-text content: {relative}")

    required_licenses = {
        "packages/sie_server_rust/vendor/candle-cublaslt/LICENSE-APACHE",
        "packages/sie_server_rust/vendor/candle-cublaslt/LICENSE-MIT",
        "packages/sie_server_rust/vendor/candle-layer-norm/LICENSE",
        "packages/sie_server_rust/vendor/candle-layer-norm/LICENSE-APACHE",
        "packages/sie_server_rust/vendor/candle-layer-norm/LICENSE-MIT",
        "packages/sie_server_rust/vendor/candle-rotary/LICENSE-APACHE",
        "packages/sie_server_rust/vendor/candle-rotary/LICENSE-MIT",
    }
    if not required_licenses.issubset(actual):
        errors.append("Candle vendored license set is incomplete")

    def walk_paths(value: Any) -> list[str]:
        found: list[str] = []
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "path" and isinstance(item, str):
                    found.append(item)
                else:
                    found.extend(walk_paths(item))
        elif isinstance(value, list):
            for item in value:
                found.extend(walk_paths(item))
        return found

    for manifest in root.rglob("Cargo.toml"):
        data = tomllib.loads(manifest.read_text())
        for dependency_path in walk_paths(data):
            if not (manifest.parent / dependency_path).resolve().exists():
                errors.append(
                    f"Candle manifest path does not resolve: {manifest.relative_to(ROOT)} -> {dependency_path}"
                )
    return errors


def docker_copy_errors() -> list[str]:
    errors: list[str] = []
    dockerfiles = [
        ROOT / "packages/sie_server/Dockerfile.cpu",
        ROOT / "packages/sie_server/Dockerfile.cuda12",
        ROOT / "packages/sie_server/Dockerfile.cuda13",
        ROOT / "packages/sie_gateway/Dockerfile",
        ROOT / "packages/sie_config/Dockerfile",
        ROOT / "packages/sie_mcp/Dockerfile",
        ROOT / "packages/sie_server_sidecar/Dockerfile",
        ROOT / "packages/sie_server_rust/Dockerfile",
        ROOT / "packages/sie_server_rust/Dockerfile.candle",
    ]
    for dockerfile in dockerfiles:
        logical_text = dockerfile.read_text().replace("\\\n", " ")
        for line_number, line in enumerate(logical_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped.startswith("COPY "):
                continue
            tokens = shlex.split(stripped)
            if any(token.startswith("--from=") for token in tokens[1:]):
                continue
            arguments = [token for token in tokens[1:] if not token.startswith("--")]
            for source in arguments[:-1]:
                if source.startswith("/") or "$" in source:
                    errors.append(
                        f"{dockerfile.relative_to(ROOT)}:{line_number}: unsupported release COPY source {source}"
                    )
                    continue
                matches = list(ROOT.glob(source))
                if not matches:
                    errors.append(f"{dockerfile.relative_to(ROOT)}:{line_number}: missing release COPY source {source}")
        for line in logical_text.splitlines():
            if (
                "org.opencontainers.image.source=" in line
                and 'org.opencontainers.image.source="https://github.com/superlinked/sie"' not in line
            ):
                errors.append(f"{dockerfile.relative_to(ROOT)} has a non-public OCI source label")
    return errors


def docker_release_errors() -> list[str]:
    errors = [*candle_source_errors(), *docker_copy_errors()]
    matrix = load_json(".github/release-matrix.json")
    pairs = {(platform, bundle) for platform in matrix.get("platforms", []) for bundle in matrix.get("bundles", [])}
    pairs.update((item.get("platform"), item.get("bundle")) for item in matrix.get("include", []))
    expected_pairs = {
        (platform, bundle)
        for platform in ("cuda12", "cpu")
        for bundle in ("default", "ctranslate2", "sglang", "transformers5")
    } | {
        ("cuda12", "sglang-embedding"),
        ("cuda12", "sglang-vision-extract"),
        ("cuda13", "sglang-cu130"),
        ("cuda13", "sglang-qwen4"),
        ("cuda13", "tensorrt-llm"),
    }
    if pairs != expected_pairs:
        errors.append("Docker release matrix differs from the supported server pairs")

    values = (ROOT / "deploy/helm/sie-cluster/values.yaml").read_text()
    chart_images = set(re.findall(r"repository:\s*ghcr\.io/superlinked/(sie-[a-z-]+)", values))
    if chart_images != PUBLIC_IMAGE_NAMES:
        errors.append(f"chart-advertised SIE repositories differ from release set: {sorted(chart_images)}")

    workflow = (ROOT / ".github/workflows/publish-docker.yml").read_text()
    if "inputs.publish == true" not in workflow or PUBLISHING_LATCH not in workflow:
        errors.append("Docker release is missing its dual publication latch")
    if "needs: [matrix, verify]" not in workflow:
        errors.append("Docker latest aliases are not ordered after full-set verification")
    docker_task = (ROOT / "tools/mise_tasks/docker_task.py").read_text()
    for label in (
        "org.opencontainers.image.revision={revision}",
        "org.opencontainers.image.source=https://github.com/superlinked/sie",
    ):
        if docker_task.count(label) < REQUIRED_OCI_LABEL_OCCURRENCES:
            errors.append(f"server and singleton builds must both carry OCI label {label}")
    return errors


def helm_release_errors() -> list[str]:
    errors: list[str] = []
    chart = (ROOT / "deploy/helm/sie-cluster/Chart.yaml").read_text()
    version_match = re.search(r"^version:\s*([^\s#]+)", chart, re.MULTILINE)
    app_match = re.search(r"^appVersion:\s*([^\s#]+)", chart, re.MULTILINE)
    if not version_match or not app_match or app_match.group(1) != f"v{version_match.group(1)}":
        errors.append("Helm Chart version and appVersion must share the vX.Y.Z release identity")

    helm = tomllib.loads((ROOT / "mise.toml").read_text())["tools"]["helm"]
    workflow = (ROOT / ".github/workflows/release-helm.yml").read_text()
    workflow += (ROOT / ".github/workflows/publish-helm.yml").read_text()
    required = (
        "ref: ${{ inputs.sha }}",
        "mise run helm -- dependencies",
        "mise run helm -- lint --set payloadStore.enabled=false",
        "mise run helm -- template --set payloadStore.enabled=false",
        "mise run helm -- package --destination artifact",
        "inputs.publish == true",
        PUBLISHING_LATCH,
        "packages: write",
        f"mise --no-config exec helm@{helm} -- python3 tools/ci/publish_helm_archive.py",
    )
    missing = [item for item in required if item not in workflow]
    if missing:
        errors.append(f"Helm release workflow is missing contract elements: {missing}")
    if "latest" in workflow or "alias" in workflow:
        errors.append("Helm release must not move a floating chart alias")

    docker_task = (ROOT / "tools/mise_tasks/docker_task.py").read_text()
    if ":v{validate_version(version)}" not in docker_task:
        errors.append("Docker versioned tags must match the chart's v-prefixed appVersion")
    return errors


def validate() -> list[str]:
    errors = [
        *release_config_errors(),
        *license_policy_errors(),
        *release_workflow_errors(),
        *policy_job_errors((ROOT / ".github/workflows/ci.yml").read_text()),
        *release_app_errors(),
        *publisher_job_errors(),
        *workflow_authority_errors(workflow_texts()),
        *audio_release_errors(),
        *docker_release_errors(),
        *helm_release_errors(),
        *workflow_pin_errors(),
    ]
    if python_matrices() != (PYTHON_DISTRIBUTIONS, PYTHON_DISTRIBUTIONS):
        errors.append("Python build/publish matrices differ from the exact 13-package contract")
    if npm_matrix() != NPM_PACKAGES:
        errors.append("npm publish matrix differs from the exact six-package contract")
    if not (ROOT / "pnpm-lock.yaml").is_file() or (ROOT / "packages/sie_ts_sdk/pnpm-lock.yaml").exists():
        errors.append("root pnpm lock must be the only TypeScript lock authority")
    return errors


def main() -> int:
    errors = validate()
    if errors:
        print("\n".join(f"ERROR: {error}" for error in errors))
        return 1
    print("Public release contract passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
