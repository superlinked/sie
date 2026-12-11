from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.ci import build_audio_prep_release_asset as audio
from tools.ci import build_sidecar_release_asset as sidecar
from tools.ci import publish_helm_archive as helm
from tools.ci import release_artifact as artifact
from tools.ci import restore_release_artifact as restore

IDENTITY = {"version": "0.7.4", "tag_name": "v0.7.4", "source_revision": "a" * 40, "run_id": "1234"}


def test_provenance_roundtrip_and_identical_restamp(tmp_path):
    (tmp_path / "tested.whl").write_bytes(b"tested wheel")
    first = artifact.create_manifest(tmp_path, kind="python", **IDENTITY)
    assert artifact.create_manifest(tmp_path, kind="python", **IDENTITY) == first
    assert artifact.validate_manifest(tmp_path, kind="python", **IDENTITY) == first


@pytest.mark.parametrize("field", ["version", "tag_name", "source_revision", "run_id", "repository"])
def test_wrong_provenance_identity_is_rejected(tmp_path, field):
    (tmp_path / "tested.whl").write_bytes(b"tested wheel")
    data = artifact.create_manifest(tmp_path, kind="python", **IDENTITY)
    data[field] = "wrong"
    (tmp_path / artifact.MANIFEST).write_text(json.dumps(data))
    with pytest.raises(ValueError, match="provenance mismatch"):
        artifact.validate_manifest(tmp_path, **IDENTITY)


@pytest.mark.parametrize("change", ["bytes", "missing", "extra", "symlink"])
def test_provenance_requires_exact_payload_file_set(tmp_path, change):
    payload = tmp_path / "image.tar"
    payload.write_bytes(b"tested")
    artifact.create_manifest(tmp_path, kind="docker", **IDENTITY)
    if change == "bytes":
        payload.write_bytes(b"unseen")
    elif change == "missing":
        payload.unlink()
    elif change == "extra":
        (tmp_path / "extra").write_text("unexpected")
    else:
        (tmp_path / "extra").symlink_to(payload)
    with pytest.raises(ValueError, match="artifact"):
        artifact.validate_manifest(tmp_path, **IDENTITY)


def test_provenance_cannot_replace_different_existing_output(tmp_path):
    payload = tmp_path / "image.tar"
    payload.write_bytes(b"tested")
    artifact.create_manifest(tmp_path, kind="docker", **IDENTITY)
    payload.write_bytes(b"unseen")
    with pytest.raises(ValueError, match="replace different"):
        artifact.create_manifest(tmp_path, kind="docker", **IDENTITY)


def test_audio_builder_supports_same_source_and_output_path(tmp_path, monkeypatch):
    wheel = tmp_path / "audio.whl"
    wheel.write_bytes(b"native wheel")
    validated = []
    module = SimpleNamespace(
        build_audio_prep_wheel=lambda *_args, **_kwargs: wheel,
        _validate_wheel=validated.append,
    )
    monkeypatch.setattr(audio, "load_build_wheel", lambda *_: module)
    assert audio.main(["--out", str(tmp_path)]) == 0
    assert validated == [wheel]
    assert wheel.read_bytes() == b"native wheel"


@pytest.mark.parametrize("glibc", ["2.17", "2.36", "2.38"])
def test_sidecar_binary_checks_architecture_and_glibc_floor(tmp_path, monkeypatch, glibc):
    binary = tmp_path / "sidecar"
    binary.write_bytes(b"\x7fELF\x02\x01" + b"\0" * 12 + b"\x3e\0")
    monkeypatch.setattr(
        sidecar,
        "capture",
        lambda command: f"GLIBC_{glibc}" if "--version-info" in command else "(NEEDED) Shared library: [libc.so.6]",
    )
    if glibc == "2.38":
        with pytest.raises(ValueError, match="glibc requirement"):
            sidecar.inspect_abi(binary)
    else:
        assert sidecar.inspect_abi(binary)["glibc_minimum"] == glibc
    binary.write_bytes(b"\x7fELF\x02\x01" + b"\0" * 12 + b"\xb7\0")
    with pytest.raises(ValueError, match="x86_64"):
        sidecar.inspect_abi(binary)


@pytest.mark.parametrize("remote", [b"tested chart", b"different chart", None])
def test_chart_publisher_only_uploads_missing_exact_archive(tmp_path, monkeypatch, remote):
    chart = tmp_path / "sie-cluster-0.7.4.tgz"
    chart.write_bytes(b"tested chart")
    artifact.create_manifest(tmp_path, kind="helm", **IDENTITY)
    calls = []
    uploaded = False

    def execute(command, **_kwargs):
        nonlocal uploaded
        calls.append(command)
        if command[1] == "show":
            return subprocess.CompletedProcess(command, 0, SHOWN_CHART, "")
        if command[1] == "push":
            uploaded = True
        if command[1] == "pull":
            if remote is None and not uploaded:
                return subprocess.CompletedProcess(command, 1, "", "manifest unknown")
            destination = Path(command[-1]) / chart.name
            destination.write_bytes(remote if remote is not None else chart.read_bytes())
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(helm.subprocess, "run", execute)
    kwargs = {key: value for key, value in IDENTITY.items() if key != "tag_name"}
    if remote == b"different chart":
        with pytest.raises(ValueError, match="remote chart differs"):
            helm.publish(tmp_path, **kwargs)
    else:
        helm.publish(tmp_path, **kwargs)
    assert uploaded == (remote is None)
    assert calls[0][1] == "show"
    assert all(command[1] in {"pull", "push"} for command in calls[1:])


CHART_SOURCE = "home: https://github.com/superlinked/sie\nsources:\n- https://github.com/superlinked/sie\n"
SHOWN_CHART = f"{CHART_SOURCE}name: sie-cluster\nversion: 0.7.4\n"


@pytest.mark.parametrize(
    ("shown", "error"),
    [
        *(
            (f"{CHART_SOURCE}{identity}", "must declare exactly")
            for identity in (
                "name: sie-cluster\nversion: 0.7.3\n",
                "name: sie-cluster\nversion: 99.0.0\n",
                "name: other-chart\nversion: 0.7.4\n",
                "name: sie-cluster\n",
                "name: sie-cluster\nversion: 0.7.4\nversion: 0.7.3\n",
                "name: sie-cluster\nversion: '0.7.4'\n",
                "dependencies:\n- name: sie-cluster\n  version: 0.7.4\n",
            )
        ),
        ("name: sie-cluster\nversion: 0.7.4\n", "must declare exactly"),
        (SHOWN_CHART.replace("home: https://github.com/superlinked/sie", "home: https://example.invalid"), "source"),
        (SHOWN_CHART.replace("- https://github.com/superlinked/sie", "- https://example.invalid"), "source"),
        (SHOWN_CHART.replace("sources:\n", "sources:\n- https://example.invalid\n"), "source"),
        (SHOWN_CHART.replace("sources:\n- https://github.com/superlinked/sie\n", ""), "source"),
        (f"annotations:\n  org.opencontainers.image.source: https://example.invalid\n{SHOWN_CHART}", "annotations"),
        (f"annotations:\n  Org.OpenContainers.Image.Url: https://example.invalid\n{SHOWN_CHART}", "annotations"),
    ],
)
def test_chart_publisher_refuses_a_chart_declaring_another_identity(tmp_path, monkeypatch, shown, error):
    (tmp_path / "sie-cluster-0.7.4.tgz").write_bytes(b"tested chart")
    artifact.create_manifest(tmp_path, kind="helm", **IDENTITY)
    calls = []

    def execute(command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, shown, "")

    monkeypatch.setattr(helm.subprocess, "run", execute)
    kwargs = {key: value for key, value in IDENTITY.items() if key != "tag_name"}
    with pytest.raises(ValueError, match=error):
        helm.publish(tmp_path, **kwargs)
    assert [command[1] for command in calls] == ["show"]


def test_chart_publisher_reports_why_helm_cannot_read_the_chart(tmp_path, monkeypatch):
    monkeypatch.setattr(
        helm.subprocess,
        "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(command, 1, "", "Error: cannot load Chart.yaml"),
    )
    with pytest.raises(RuntimeError, match="cannot load Chart"):
        helm.check_chart_identity(tmp_path / "sie-cluster-0.7.4.tgz", "0.7.4")


@pytest.mark.skipif(shutil.which("helm") is None, reason="needs helm")
@pytest.mark.parametrize(
    ("declared", "extra", "error"),
    [
        ("0.7.4", "", None),
        ("0.7.3", "", "must declare exactly"),
        ("0.7.4", "annotations:\n  org.opencontainers.image.source: https://example.invalid\n", "annotations"),
    ],
)
def test_chart_identity_reads_the_packaged_chart(tmp_path, declared, extra, error):
    source = tmp_path / "sie-cluster"
    source.mkdir()
    (source / "Chart.yaml").write_text(f"apiVersion: v2\nname: sie-cluster\nversion: {declared}\n{CHART_SOURCE}{extra}")
    subprocess.run(["helm", "package", str(source), "-d", str(tmp_path)], check=True, capture_output=True)  # noqa: S603, S607
    chart = tmp_path / "sie-cluster-0.7.4.tgz"
    (tmp_path / f"sie-cluster-{declared}.tgz").rename(chart)
    if error is None:
        helm.check_chart_identity(chart, "0.7.4")
    else:
        with pytest.raises(ValueError, match=error):
            helm.check_chart_identity(chart, "0.7.4")


@pytest.mark.parametrize("mode", ["missing", "valid", "wrong_sha", "expired"])
def test_retry_restores_only_original_retained_bytes(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "release")
    (tmp_path / "image.tar").write_bytes(b"retained tested bytes")
    artifact.create_manifest(tmp_path, kind="docker", **IDENTITY)
    record = {
        "name": "docker-service-sie-config-0.7.4",
        "expired": mode == "expired",
        "workflow_run": {"id": 1234, "head_sha": "b" * 40 if mode == "wrong_sha" else IDENTITY["source_revision"]},
    }
    pages = [{"artifacts": [] if mode == "missing" else [record]}]
    monkeypatch.setattr(restore.subprocess, "check_output", lambda *_args, **_kwargs: json.dumps(pages))
    commands = []
    monkeypatch.setattr(restore.subprocess, "run", lambda command, **_kwargs: commands.append(command))
    if mode in {"wrong_sha", "expired"}:
        with pytest.raises(ValueError, match="original release artifact"):
            restore.restore(tmp_path, name=record["name"], kind="docker", **IDENTITY)
        assert commands == []
    else:
        assert restore.restore(tmp_path, name=record["name"], kind="docker", **IDENTITY) == (mode == "valid")
        assert all(command[:3] == ["gh", "run", "download"] for command in commands)


def test_retry_evidence_must_match_retained_image_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "release")
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    (archive_dir / "image.tar").write_bytes(b"retained tested bytes")
    artifact.create_manifest(archive_dir, kind="docker", **IDENTITY)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    record = {
        "name": "docker-evidence-service-sie-config-0.7.4",
        "expired": False,
        "workflow_run": {"id": 1234, "head_sha": IDENTITY["source_revision"]},
    }
    monkeypatch.setattr(
        restore.subprocess, "check_output", lambda *_args, **_kwargs: json.dumps([{"artifacts": [record]}])
    )
    monkeypatch.setattr(restore.subprocess, "run", lambda *_args, **_kwargs: None)
    provenance = evidence / "provenance.json"
    provenance.write_bytes((archive_dir / "provenance.json").read_bytes())
    kwargs = {"name": record["name"], "kind": "docker", "evidence_of": archive_dir, **IDENTITY}
    assert restore.restore(evidence, **kwargs)
    provenance.write_text("different image evidence")
    with pytest.raises(ValueError, match="differs from its retained archive"):
        restore.restore(evidence, **kwargs)


def test_candidate_retry_binds_api_pr_head_and_retained_merge_source(tmp_path, monkeypatch):
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps({"pull_request": {"head": {"sha": "b" * 40}}}))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    monkeypatch.setenv("GITHUB_SHA", IDENTITY["source_revision"])
    directory = tmp_path / "archive"
    directory.mkdir()
    (directory / "image.tar").write_bytes(b"tested candidate image")
    manifest = artifact.create_manifest(directory, kind="docker", **IDENTITY)
    record = {
        "name": "docker-service-sie-config-0.7.4",
        "expired": False,
        "workflow_run": {"id": 1234, "head_sha": "b" * 40},
    }
    monkeypatch.setattr(
        restore.subprocess, "check_output", lambda *_args, **_kwargs: json.dumps([{"artifacts": [record]}])
    )
    commands = []
    monkeypatch.setattr(restore.subprocess, "run", lambda command, **_kwargs: commands.append(command))
    kwargs = {"name": record["name"], "kind": "docker", **IDENTITY}
    assert restore.restore(directory, **kwargs)
    assert len(commands) == 1

    monkeypatch.setenv("GITHUB_SHA", "c" * 40)
    with pytest.raises(ValueError, match="workflow merge SHA"):
        restore.restore(directory, **kwargs)
    monkeypatch.setenv("GITHUB_SHA", IDENTITY["source_revision"])
    event_path.write_text(json.dumps({"pull_request": {"head": {"sha": "not-a-sha"}}}))
    with pytest.raises(ValueError, match="full pull request head SHA"):
        restore.restore(directory, **kwargs)
    assert len(commands) == 1

    event_path.write_text(json.dumps({"pull_request": {"head": {"sha": "b" * 40}}}))
    manifest["source_revision"] = "b" * 40
    (directory / "provenance.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="provenance mismatch: source_revision"):
        restore.restore(directory, **kwargs)
