from __future__ import annotations

import json
import subprocess
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

from tools.ci import cuda13_image_smoke
from tools.ci.release_artifact import create_manifest
from tools.mise_tasks import docker_task

FULL_SHA = "a" * 40
IMAGE_ID = "sha256:" + "b" * 64
VERSION = "0.7.4"
IMAGE = f"ghcr.io/superlinked/sie-config:v{VERSION}"
MATRIX = docker_task.DEFAULT_MATRIX


@pytest.fixture
def complete_source(tmp_path: Path, monkeypatch):
    bundles = tmp_path / "packages/sie_server/bundles"
    bundles.mkdir(parents=True)
    for name in (
        "default",
        "ctranslate2",
        "sglang",
        "sglang-embedding",
        "transformers5",
        "sglang-vision-extract",
        "sglang-cu130",
        "sglang-qwen4",
        "tensorrt-llm",
    ):
        platform = "cuda13" if name in {"sglang-cu130", "sglang-qwen4", "tensorrt-llm"} else "cuda12"
        (bundles / f"{name}.yaml").write_text(f"name: {name}\nplatform: {platform}\n")
    monkeypatch.setattr(docker_task, "ROOT", tmp_path)
    return docker_task.load_release_matrix(MATRIX)


def metadata(image: str = IMAGE):
    return {"image": image, "image_id": IMAGE_ID, "os": "linux", "architecture": "amd64"}


def archive(tmp_path: Path, image: str = IMAGE):
    (tmp_path / "image.tar").write_bytes(b"same tested image bytes")
    return create_manifest(
        tmp_path,
        kind="docker",
        version=VERSION,
        tag_name=f"v{VERSION}",
        source_revision=FULL_SHA,
        run_id="1234",
        metadata=metadata(image),
    )


def test_release_matrix_resolves_exact_thirteen_pairs(complete_source):
    assert {(target.platform, target.bundle) for target in complete_source} == {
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
    assert len(complete_source) == 13


def test_release_matrix_fails_closed_for_absent_bundle(complete_source, tmp_path):
    (tmp_path / "packages/sie_server/bundles/ctranslate2.yaml").unlink()
    with pytest.raises(ValueError, match="release bundle does not exist: ctranslate2"):
        docker_task.load_release_matrix(MATRIX)


def test_bundle_requires_its_adapter_source(complete_source, tmp_path):
    (tmp_path / "packages/sie_server/bundles/ctranslate2.yaml").write_text(
        "adapters: [sie_server.adapters.ctranslate2]\n"
    )
    with pytest.raises(ValueError, match="adapter source is missing"):
        docker_task.load_release_matrix(MATRIX)


def test_release_matrix_rejects_duplicates(tmp_path):
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps({"platforms": ["cpu", "cpu"], "bundles": ["default"]}))
    with pytest.raises(ValueError, match="duplicate"):
        docker_task.load_release_matrix(path)


def test_release_matrix_rejects_bundle_platform_disagreement(complete_source):
    with pytest.raises(ValueError, match="disagrees"):
        docker_task.validate_target(docker_task.ServerTarget("cuda13", "default"))


def test_build_commands_only_load_source_bound_images():
    for command in (
        docker_task.build_server_command(
            registry="ghcr.io/superlinked",
            version=VERSION,
            target=docker_task.ServerTarget("cpu", "default"),
            source_revision=FULL_SHA,
        ),
        docker_task.build_service_command(
            registry="ghcr.io/superlinked",
            version=VERSION,
            service="sie-config",
            source_revision=FULL_SHA,
        ),
    ):
        assert command[-3:] == ["--output", "type=docker,compression=gzip,compression-level=1", "."]
        assert "--load" not in command
        assert "--push" not in command
        assert f"org.opencontainers.image.revision={FULL_SHA}" in command
        assert "org.opencontainers.image.source=https://github.com/superlinked/sie" in command
    with pytest.raises(ValueError, match="full 40-character"):
        docker_task.validate_source_revision("abc123")
    with pytest.raises(SystemExit):
        docker_task.parser().parse_args(
            [
                "build-service",
                "--registry",
                "local",
                "--version",
                "0.0.0",
                "--service",
                "sie-config",
                "--source-revision",
                FULL_SHA,
                "--push",
            ]
        )


@pytest.mark.parametrize("bundle", ["sglang-cu130", "tensorrt-llm"])
def test_release_cuda13_smoke_uses_qualified_driverless_checks(bundle, monkeypatch):
    image = f"ghcr.io/superlinked/sie-server:v{VERSION}-cuda13-{bundle}"
    commands = []
    monkeypatch.setattr(docker_task, "run", commands.append)

    docker_task.smoke_image(image, bundle=bundle)

    assert commands == cuda13_image_smoke.docker_commands(bundle, image)
    assert len(commands) == 2
    for command in commands:
        assert command[:7] == ["docker", "run", "--rm", "--pull", "never", "--network", "none"]
        assert "HF_HUB_OFFLINE=1" in command
        assert "TRANSFORMERS_OFFLINE=1" in command
    assert commands[0][-2] == "-c"
    assert commands[0][-1] == cuda13_image_smoke.validation_script(bundle)
    assert "import tensorrt_llm" not in commands[0][-1]
    assert "import sglang" not in commands[0][-1]
    assert commands[1][-6:] == [image, "resolve-deps", "--bundle", bundle, "--models-dir", "/app/models"]


@pytest.mark.parametrize("bundle", ["sglang", "sglang-embedding", "sglang-vision-extract"])
def test_cuda12_sglang_smoke_checks_the_prebuilt_flashinfer_modules(bundle, monkeypatch):
    commands = []
    monkeypatch.setattr(docker_task, "run", commands.append)

    docker_task.smoke_image(IMAGE, bundle=bundle, platform="cuda12")

    assert commands[0][-1] == (
        "import sie_server, sie_sdk, sie_audio_prep, torch, transformers; import sglang; "
        + docker_task._FLASHINFER_JIT_CACHE_CHECK
        + "print('release image imports passed')"
    )


def test_cpu_sglang_smoke_does_not_expect_gpu_kernel_caches(monkeypatch):
    commands = []
    monkeypatch.setattr(docker_task, "run", commands.append)

    docker_task.smoke_image(IMAGE, bundle="sglang", platform="cpu")

    assert "flashinfer_jit_cache" not in commands[0][-1]


@pytest.mark.parametrize(
    ("bundle", "extra_import"),
    [
        ("default", ""),
        ("transformers5", ""),
        ("ctranslate2", "import ctranslate2; "),
        ("sglang", "import sglang; "),
        ("sglang-embedding", "import sglang; "),
        ("sglang-vision-extract", "import sglang; "),
        (None, ""),
    ],
)
def test_other_release_images_keep_existing_smoke_checks(bundle, extra_import, monkeypatch):
    commands = []
    monkeypatch.setattr(docker_task, "run", commands.append)
    docker_task.smoke_image(IMAGE, bundle=bundle)
    expected = ["docker", "run", "--rm", "--pull", "never", "--network", "none"]
    if bundle is None:
        expected.extend([IMAGE, "--help"])
    else:
        expected.extend(
            [
                "--entrypoint",
                "python",
                IMAGE,
                "-c",
                "import sie_server, sie_sdk, sie_audio_prep, torch, transformers; "
                + extra_import
                + "print('release image imports passed')",
            ]
        )
    assert commands == [expected]


@pytest.mark.parametrize("bundle", ["sglang-cu130", "tensorrt-llm"])
@pytest.mark.parametrize("failed_check", ["imports", "resolve-deps"])
def test_failed_cuda13_release_smoke_never_exports_image(bundle, failed_check, monkeypatch, tmp_path):
    commands = []

    def run(command):
        commands.append(command)
        if (failed_check == "imports" and "-c" in command) or (
            failed_check == "resolve-deps" and "resolve-deps" in command
        ):
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(docker_task, "run", run)
    export = Mock()
    monkeypatch.setattr(docker_task, "export_image", export)
    monkeypatch.setattr(
        docker_task.sys,
        "argv",
        [
            "docker_task.py",
            "build-server",
            "--registry",
            "ghcr.io/superlinked",
            "--version",
            VERSION,
            "--platform",
            "cuda13",
            "--bundle",
            bundle,
            "--source-revision",
            FULL_SHA,
            "--run-id",
            "1234",
            "--archive-dir",
            str(tmp_path / "artifact"),
        ],
    )

    assert docker_task.main() == 1
    export.assert_not_called()
    assert len(commands) == (2 if failed_check == "imports" else 3)


def build_server_argv(tmp_path: Path, platform: str, bundle: str) -> list[str]:
    return [
        "docker_task.py",
        "build-server",
        "--registry",
        "ghcr.io/superlinked",
        "--version",
        VERSION,
        "--platform",
        platform,
        "--bundle",
        bundle,
        "--source-revision",
        FULL_SHA,
        "--run-id",
        "1234",
        "--archive-dir",
        str(tmp_path / "artifact"),
    ]


@pytest.mark.parametrize(
    ("platform", "bundle", "checked"),
    [
        ("cuda12", "sglang", True),
        ("cuda12", "sglang-embedding", True),
        ("cuda12", "sglang-vision-extract", True),
        ("cuda13", "sglang-cu130", True),
        ("cuda12", "default", True),
        ("cpu", "sglang", False),
        ("cpu", "default", False),
    ],
)
def test_gpu_release_images_check_the_engine_launch_contract_before_export(
    platform, bundle, checked, monkeypatch, tmp_path
):
    events = []
    monkeypatch.setattr(docker_task, "run", lambda command: events.append("run"))
    monkeypatch.setattr(
        docker_task.engine_launch_contract, "check", lambda image, bundle: events.append(("contract", image, bundle))
    )
    monkeypatch.setattr(docker_task, "export_image", lambda *args, **kwargs: events.append("export"))
    monkeypatch.setattr(docker_task.sys, "argv", build_server_argv(tmp_path, platform, bundle))

    assert docker_task.main() == 0

    image = f"ghcr.io/superlinked/sie-server:v{VERSION}-{platform}-{bundle}"
    contract = [("contract", image, bundle)] if checked else []
    assert [event for event in events if event != "run"] == [*contract, "export"]


def test_failed_engine_launch_contract_never_exports_image(monkeypatch, tmp_path):
    monkeypatch.setattr(docker_task, "run", lambda command: None)

    def failing(image, bundle):
        raise ValueError("engine launch contract failed for sglang-cu130")

    monkeypatch.setattr(docker_task.engine_launch_contract, "check", failing)
    export = Mock()
    monkeypatch.setattr(docker_task, "export_image", export)
    monkeypatch.setattr(docker_task.sys, "argv", build_server_argv(tmp_path, "cuda13", "sglang-cu130"))

    assert docker_task.main() == 1
    export.assert_not_called()


def test_complete_set_verified_before_alias_commands(complete_source, monkeypatch, tmp_path):
    commands = []

    def fail_verification(*_args, **_kwargs):
        raise RuntimeError("incomplete")

    monkeypatch.setattr(docker_task, "verify_release", fail_verification)
    monkeypatch.setattr(docker_task, "run", commands.append)
    with pytest.raises(RuntimeError, match="incomplete"):
        docker_task.move_aliases(
            "ghcr.io/superlinked",
            VERSION,
            complete_source,
            evidence_dir=tmp_path,
            source_revision=FULL_SHA,
            run_id="1234",
        )
    assert commands == []


def _dockerfile_logical_lines(text: str) -> list[str]:
    logical: list[str] = []
    buffer = ""
    for line in text.splitlines():
        stripped = line.strip()
        buffer = f"{buffer} {stripped}".strip() if buffer else stripped
        if buffer.endswith("\\"):
            buffer = buffer[:-1].rstrip()
            continue
        logical.append(buffer)
        buffer = ""
    if buffer:
        logical.append(buffer)
    return logical


@pytest.mark.parametrize(
    "dockerfile",
    ["Dockerfile.cpu", "Dockerfile.cuda12", "Dockerfile.cuda13"],
)
def test_bundle_image_installs_are_constrained_to_the_lock(dockerfile: str) -> None:
    text = (Path(__file__).resolve().parents[3] / "packages" / "sie_server" / dockerfile).read_text()
    assert "COPY uv.lock /tmp/uv.lock" in text
    assert "COPY packages/sie_server/bundle-locks /tmp/bundle-locks" in text
    assert "ARG TARGETARCH" in text
    assert 'test "$(uv --version)" = "uv 0.9.28"' in text
    logical = _dockerfile_logical_lines(text)
    check = next(i for i, line in enumerate(logical) if "sie_server.bundle_lock check" in line)
    sync = next(i for i, line in enumerate(logical) if "uv pip sync" in line)
    assert check < sync
    assert "--no-config --python /app/.venv/bin/python" in logical[sync]
    assert "--target /app/bundle-libs" in logical[sync]
    assert "${BUNDLE}-${TARGETARCH}/pylock.toml" in logical[sync]
    assert "sie_server.bundle_lock verify" in logical[sync]
    assert "--installed /app/bundle-libs --receipt /app/bundle-libs-inventory.json" in logical[sync]
    assert "pip freeze --path /app/bundle-libs > /app/bundle-libs-freeze.txt" in text
    for receipt in ("bundle-libs-freeze.txt", "bundle-libs-inventory.json"):
        assert f"/app/{receipt} /app/{receipt}" in text
    assert "-r /tmp/bundle-requirements.txt" not in text


def test_image_builds_leave_out_python_bytecode():
    assert "**/__pycache__" in (docker_task.ROOT / ".dockerignore").read_text().splitlines()


def test_expected_release_set_has_eighteen_tags_and_six_names(complete_source):
    images = docker_task.expected_versioned_images("ghcr.io/superlinked", VERSION, complete_source)
    assert len(images) == len(set(images)) == 18
    assert len({image.split(":")[0] for image in images}) == 6
    assert f"ghcr.io/superlinked/sie-server-rust:v{VERSION}-cuda12-sm89" in images


def test_export_saves_inspected_image_and_records_same_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(docker_task, "inspect_loaded", lambda *_: metadata())
    commands = []

    def save(command):
        commands.append(command)
        Path(command[4]).write_bytes(b"tested bytes")

    monkeypatch.setattr(docker_task, "run", save)
    manifest = docker_task.export_image(IMAGE, tmp_path, version=VERSION, source_revision=FULL_SHA, run_id="1234")
    assert commands == [["docker", "image", "save", "--output", str(tmp_path / "image.tar"), IMAGE]]
    assert manifest["metadata"] == metadata()
    assert manifest["files"][0]["size"] == len(b"tested bytes")


@pytest.mark.parametrize("change", ["revision", "archive", "image", "digest"])
def test_archive_rejects_mismatched_binding_before_push(tmp_path, monkeypatch, change):
    data = archive(tmp_path)
    if change == "revision":
        data["source_revision"] = "c" * 40
    if change == "image":
        data["metadata"]["image"] = IMAGE + "-other"
    if change == "digest":
        data["metadata"]["image_id"] = "sha256:" + "c" * 64
    (tmp_path / "provenance.json").write_text(json.dumps(data))
    if change == "archive":
        (tmp_path / "image.tar").write_bytes(b"different")
    commands = []
    monkeypatch.setattr(docker_task, "run", commands.append)
    monkeypatch.setattr(docker_task, "inspect_loaded", lambda *_: metadata())
    with pytest.raises(ValueError, match="mismatch"):
        docker_task.publish_archive(IMAGE, tmp_path, version=VERSION, source_revision=FULL_SHA, run_id="1234")
    assert not any(command[1] == "push" for command in commands)


@pytest.mark.parametrize("existing", [None, IMAGE_ID, "sha256:" + "c" * 64])
def test_publication_loads_same_archive_and_never_rebuilds_or_clobbers(tmp_path, monkeypatch, existing):
    archive(tmp_path)
    commands = []
    monkeypatch.setattr(docker_task, "run", commands.append)
    monkeypatch.setattr(docker_task, "inspect_loaded", lambda *_: metadata())
    monkeypatch.setattr(
        docker_task, "remote_image_id", lambda _image, **kwargs: existing if kwargs.get("allow_missing") else IMAGE_ID
    )
    if existing is not None and existing != IMAGE_ID:
        with pytest.raises(ValueError, match="overwrite"):
            docker_task.publish_archive(IMAGE, tmp_path, version=VERSION, source_revision=FULL_SHA, run_id="1234")
    else:
        docker_task.publish_archive(IMAGE, tmp_path, version=VERSION, source_revision=FULL_SHA, run_id="1234")
    assert commands[0] == ["docker", "image", "load", "--input", str(tmp_path / "image.tar")]
    assert all("build" not in command and "buildx" not in command for command in commands)
    assert (["docker", "push", IMAGE] in commands) == (existing is None)


@pytest.mark.parametrize(
    "image",
    [
        f"ghcr.io/superlinked/sie-server:v{VERSION}-cpu-other",
        f"ghcr.io/superlinked/sie-config:v{VERSION}-cpu",
        f"ghcr.io/superlinked/sie-other:v{VERSION}",
        f"ghcr.io/superlinked/sie-server:latest-cpu-default:v{VERSION}",
    ],
)
def test_publication_refuses_an_image_outside_the_release_matrix(tmp_path, monkeypatch, image):
    archive(tmp_path, image)
    commands = []
    monkeypatch.setattr(docker_task, "run", commands.append)
    with pytest.raises(ValueError, match="release matrix"):
        docker_task.publish_archive(image, tmp_path, version=VERSION, source_revision=FULL_SHA, run_id="1234")
    assert commands == []


def test_publication_accepts_every_image_of_the_release_matrix(monkeypatch):
    images = docker_task.expected_versioned_images(
        docker_task.PUBLIC_REGISTRY, VERSION, docker_task.load_release_matrix(check_bundles=False)
    )
    monkeypatch.setattr(
        docker_task, "load_image_archive", lambda *_args, **_kwargs: {"metadata": {"image_id": IMAGE_ID}}
    )
    monkeypatch.setattr(docker_task, "remote_image_id", lambda *_args, **_kwargs: IMAGE_ID)
    for image in images:
        docker_task.publish_archive(image, Path(), version=VERSION, source_revision=FULL_SHA, run_id="1234")


def test_matrix_can_skip_bundle_checks_for_a_publisher(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(docker_task, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["docker_task.py", "matrix", "--file", str(MATRIX), "--skip-bundle-check"])
    assert docker_task.main() == 0
    assert {"platform": "cpu", "bundle": "default"} in json.loads(capsys.readouterr().out)["include"]
    monkeypatch.setattr("sys.argv", ["docker_task.py", "matrix", "--file", str(MATRIX)])
    assert docker_task.main() == 1


class Registry:
    """A registry that each `docker push` leaves in the next listed state."""

    def __init__(self, *pushes: tuple[bool, str | None]) -> None:
        self.pushes = list(pushes)
        self.image_id: str | None = None
        self.push_count = 0

    def run(self, command: list[str]) -> None:
        if command[1] != "push":
            return
        self.push_count += 1
        succeeded, self.image_id = self.pushes.pop(0)
        if not succeeded:
            raise subprocess.CalledProcessError(1, command)

    def remote_image_id(self, _image: str, *, allow_missing: bool = False) -> str | None:
        assert self.image_id is not None or allow_missing
        return self.image_id


@pytest.mark.parametrize(
    ("pushes", "error", "push_count"),
    [
        pytest.param([(False, None), (True, IMAGE_ID)], None, 2, id="fails-once"),
        pytest.param([(False, IMAGE_ID)], None, 1, id="fails-after-the-image-landed"),
        pytest.param([(False, None)] * 3, subprocess.CalledProcessError, 3, id="keeps-failing"),
        pytest.param([(False, "sha256:" + "c" * 64)], ValueError, 1, id="other-image-appears"),
        pytest.param([(False, None), (True, "sha256:" + "c" * 64)], ValueError, 2, id="wrong-image-after-retry"),
    ],
)
def test_push_retries_are_bounded_and_keep_the_image_checks(tmp_path, monkeypatch, pushes, error, push_count):
    archive(tmp_path)
    registry = Registry(*pushes)
    monkeypatch.setattr(docker_task, "run", registry.run)
    monkeypatch.setattr(docker_task, "remote_image_id", registry.remote_image_id)
    monkeypatch.setattr(docker_task, "inspect_loaded", lambda *_: metadata())
    monkeypatch.setattr(docker_task.time, "sleep", lambda _seconds: None)
    with pytest.raises(error) if error else nullcontext():
        docker_task.publish_archive(IMAGE, tmp_path, version=VERSION, source_revision=FULL_SHA, run_id="1234")
    assert registry.push_count == push_count


def test_remote_inspection_does_not_treat_authorization_failure_as_absent(monkeypatch):
    monkeypatch.setattr(
        docker_task.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 1, "", "unauthorized"),
    )
    with pytest.raises(RuntimeError, match="cannot inspect"):
        docker_task.remote_image_id(IMAGE, allow_missing=True)


def test_full_set_verifier_rejects_source_or_remote_digest_mismatch(complete_source, tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    for offset, image in enumerate(
        docker_task.expected_versioned_images("ghcr.io/superlinked", VERSION, complete_source)
    ):
        data = {
            "schema": 1,
            "repository": "superlinked/sie",
            "kind": "docker",
            "version": VERSION,
            "tag_name": f"v{VERSION}",
            "source_revision": FULL_SHA,
            "run_id": "1234",
            "metadata": metadata(image),
        }
        (evidence / f"{offset}.json").write_text(json.dumps(data))
    monkeypatch.setattr(docker_task, "remote_image_id", lambda *_: IMAGE_ID)
    kwargs = {"evidence_dir": evidence, "source_revision": FULL_SHA, "run_id": "1234"}
    docker_task.verify_release("ghcr.io/superlinked", VERSION, complete_source, **kwargs)
    monkeypatch.setattr(docker_task, "remote_image_id", lambda *_: "sha256:" + "c" * 64)
    with pytest.raises(ValueError, match="differs"):
        docker_task.verify_release("ghcr.io/superlinked", VERSION, complete_source, **kwargs)
    command = ["docker_task", "evidence", "--registry", "ghcr.io/superlinked", "--version", VERSION]
    command += ["--source-revision", FULL_SHA, "--run-id", "1234", "--evidence-dir", str(evidence)]
    monkeypatch.setattr(docker_task.sys, "argv", command)
    assert docker_task.main() == 0
    (evidence / "0.json").unlink()
    assert docker_task.main() == 1
    with pytest.raises(ValueError, match="exact complete"):
        docker_task.verify_release("ghcr.io/superlinked", VERSION, complete_source, **kwargs)


def published_release(version):
    return {"tag_name": f"v{version}", "draft": False, "prerelease": False, "published_at": "2026-09-03T12:00:00Z"}


@pytest.fixture
def public_releases(monkeypatch):
    state = {"pages": [[published_release(VERSION)]], "revisions": {f"v{VERSION}": FULL_SHA}, "status": "ahead"}

    def capture(command):
        assert command == ["gh", "api", "--paginate", "--slurp", "repos/superlinked/sie/releases?per_page=100"]
        return json.dumps(state["pages"])

    def api(path):
        if path.startswith("git/ref/tags/"):
            tag = path.removeprefix("git/ref/tags/")
            return {"ref": f"refs/tags/{tag}", "object": {"type": "commit", "sha": state["revisions"][tag]}}
        assert path.startswith("compare/")
        return {"status": state["status"]}

    monkeypatch.setattr(docker_task, "capture", capture)
    monkeypatch.setattr(docker_task, "api", api)
    monkeypatch.setattr(docker_task, "verify_release", lambda *_args, **_kwargs: None)
    return state


def test_failed_old_alias_retry_never_rolls_back_newer_success(complete_source, public_releases, monkeypatch, tmp_path):
    writes = []

    def interrupted_write(command):
        if len(writes) == 1:
            raise RuntimeError("interrupted old alias job")
        writes.append(command)

    monkeypatch.setattr(docker_task, "run", interrupted_write)
    kwargs = {"evidence_dir": tmp_path, "source_revision": FULL_SHA, "run_id": "1234"}
    with pytest.raises(RuntimeError, match="interrupted old alias job"):
        docker_task.move_aliases("ghcr.io/superlinked", VERSION, complete_source, **kwargs)
    public_releases["pages"].append([published_release("0.7.5")])
    public_releases["revisions"]["v0.7.5"] = "c" * 40
    monkeypatch.setattr(docker_task, "run", writes.append)
    docker_task.move_aliases(
        "ghcr.io/superlinked",
        "0.7.5",
        complete_source,
        evidence_dir=tmp_path,
        source_revision="c" * 40,
        run_id="1235",
    )
    newer_writes = writes[1:].copy()
    assert len(newer_writes) == 18
    assert all(":v0.7.5" in command[-1] for command in newer_writes)
    docker_task.move_aliases("ghcr.io/superlinked", VERSION, complete_source, **kwargs)
    assert writes[1:] == newer_writes


def test_same_release_alias_retry_is_idempotent(complete_source, public_releases, monkeypatch, tmp_path):
    writes = []
    monkeypatch.setattr(docker_task, "run", writes.append)
    kwargs = {"evidence_dir": tmp_path, "source_revision": FULL_SHA, "run_id": "1234"}
    docker_task.move_aliases("ghcr.io/superlinked", VERSION, complete_source, **kwargs)
    first = writes.copy()
    docker_task.move_aliases("ghcr.io/superlinked", VERSION, complete_source, **kwargs)
    assert len(first) == 18
    assert writes == first + first


@pytest.mark.parametrize("state", ["invalid_version", "missing_release", "wrong_sha", "missing_tag", "diverged"])
def test_unverifiable_published_release_never_writes_aliases(
    complete_source, public_releases, monkeypatch, tmp_path, state
):
    public_releases["pages"].append([published_release("0.7.5")])
    public_releases["revisions"]["v0.7.5"] = "c" * 40
    if state == "invalid_version":
        public_releases["pages"][1][0]["tag_name"] = "vnext"
    elif state == "missing_release":
        public_releases["pages"].pop(0)
    elif state == "wrong_sha":
        public_releases["revisions"][f"v{VERSION}"] = "b" * 40
    elif state == "missing_tag":
        public_releases["revisions"]["v0.7.5"] = "invalid"
    else:
        public_releases["status"] = "diverged"
    writes = []
    monkeypatch.setattr(docker_task, "run", writes.append)
    with pytest.raises(ValueError, match=r"release|revision|version"):
        docker_task.move_aliases(
            "ghcr.io/superlinked",
            VERSION,
            complete_source,
            evidence_dir=tmp_path,
            source_revision=FULL_SHA,
            run_id="1234",
        )
    assert writes == []


def test_failed_public_release_read_never_writes_aliases(complete_source, monkeypatch, tmp_path):
    def unavailable(_command):
        raise subprocess.CalledProcessError(1, ["gh", "api"])

    monkeypatch.setattr(docker_task, "capture", unavailable)
    monkeypatch.setattr(docker_task, "verify_release", lambda *_args, **_kwargs: None)
    writes = []
    monkeypatch.setattr(docker_task, "run", writes.append)
    with pytest.raises(subprocess.CalledProcessError):
        docker_task.move_aliases(
            "ghcr.io/superlinked",
            VERSION,
            complete_source,
            evidence_dir=tmp_path,
            source_revision=FULL_SHA,
            run_id="1234",
        )
    assert writes == []


def test_published_tag_rejects_contradictory_reference_and_annotated_identity(monkeypatch):
    tag = f"v{VERSION}"
    monkeypatch.setattr(docker_task, "api", lambda _path: {"ref": "refs/tags/v0.7.5"})
    with pytest.raises(ValueError, match="reference mismatch"):
        docker_task.published_tag_revision(tag)
    reference = {"ref": f"refs/tags/{tag}", "object": {"type": "tag", "sha": "d" * 40}}
    annotated = {"tag": tag, "sha": "d" * 40, "object": {"type": "commit", "sha": FULL_SHA}}
    monkeypatch.setattr(docker_task, "api", lambda path: reference if path.startswith("git/ref/") else annotated)
    assert docker_task.published_tag_revision(tag) == FULL_SHA
    annotated["sha"] = "e" * 40
    with pytest.raises(ValueError, match="annotated tag identity mismatch"):
        docker_task.published_tag_revision(tag)


def test_draft_and_prerelease_do_not_block_current_stable_aliases(public_releases):
    public_releases["pages"].append(
        [
            {**published_release("0.7.5"), "draft": True},
            {**published_release("0.7.6"), "prerelease": True},
        ]
    )
    assert docker_task.alias_release_is_current(VERSION, FULL_SHA)


@pytest.mark.parametrize(
    "pages",
    [
        {"not": "paginated releases"},
        [[{**published_release(VERSION), "draft": "false"}]],
        [[{**published_release(VERSION), "published_at": True}]],
        [[{**published_release(VERSION), "published_at": "not a timestamp"}]],
        [[{**published_release(VERSION), "published_at": "2026-02-30T12:00:00Z"}]],
        [[published_release(VERSION), published_release(VERSION)]],
    ],
)
def test_malformed_or_duplicate_release_listing_fails_closed(public_releases, pages):
    public_releases["pages"] = pages
    with pytest.raises(ValueError, match=r"malformed|duplicated"):
        docker_task.alias_release_is_current(VERSION, FULL_SHA)
