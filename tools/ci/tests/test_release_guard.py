from __future__ import annotations

import json
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tools.ci import release_guard as guard
from tools.ci import release_recovery as recovery

SHA = "a" * 40
NOW = datetime(2026, 9, 3, tzinfo=UTC)


@pytest.mark.parametrize(
    ("version", "message"),
    [
        ("0.7.2", "new publication must be newer than the 0.7.3 seed"),
        ("0.7.3", "new publication must be newer than the 0.7.3 seed"),
        ("0.0.1", "new publication must be newer than the 0.7.3 seed"),
        ("0.7.4-rc.1", "release version must be stable X.Y.Z"),
        ("v0.7.4", "release version must be stable X.Y.Z"),
        ("01.2.3", "release version must be stable X.Y.Z"),
        ("bad", "release version must be stable X.Y.Z"),
    ],
)
def test_new_publication_rejects_seed_and_nonstable_versions(version, message):
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        guard.stable_version(version)


def published():
    return {
        "action": "published",
        "repository": {"full_name": "superlinked/sie"},
        "release": {"tag_name": "v0.7.4", "draft": False, "prerelease": False},
    }


def context():
    return {
        "GITHUB_REPOSITORY": "superlinked/sie",
        "GITHUB_EVENT_NAME": "release",
        "GITHUB_REF": "refs/tags/v0.7.4",
        "GITHUB_REF_PROTECTED": "true",
        "PUBLIC_RELEASE_PUBLISHING_ENABLED": "true",
        "GITHUB_SHA": SHA,
    }


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        (
            "GITHUB_REPOSITORY",
            "someone/fork",
            "publication requires activated protected public main and the correct event",
        ),
        (
            "GITHUB_EVENT_NAME",
            "push",
            "publication requires the exact stable published release event and tag SHA",
        ),
        (
            "GITHUB_EVENT_NAME",
            "workflow_dispatch",
            "publication requires the exact stable published release event and tag SHA",
        ),
        (
            "GITHUB_EVENT_NAME",
            "pull_request",
            "publication requires the exact stable published release event and tag SHA",
        ),
        (
            "GITHUB_REF",
            "refs/heads/feature",
            "publication requires the exact stable published release event and tag SHA",
        ),
        (
            "GITHUB_REF_PROTECTED",
            "false",
            "publication requires the exact stable published release event and tag SHA",
        ),
        (
            "PUBLIC_RELEASE_PUBLISHING_ENABLED",
            "false",
            "publication requires activated protected public main and the correct event",
        ),
        ("GITHUB_SHA", "b" * 40, "publication SHA must be the original workflow SHA"),
    ],
)
def test_actual_writer_guard_rejects_untrusted_context(key, value, message):
    guard.trusted_context(context(), SHA, event=published())
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        guard.trusted_context({**context(), key: value}, SHA, event=published())


@pytest.mark.parametrize(
    ("value", "accepted"),
    [("true", True), ("automatic", True), ("Automatic", True), ("false", False), ("", False), (None, False)],
)
def test_publication_latch_accepts_only_its_two_enabled_values(value, accepted):
    environment = {**context(), "PUBLIC_RELEASE_PUBLISHING_ENABLED": value}
    if accepted:
        guard.trusted_context(environment, SHA, event=published())
    else:
        with pytest.raises(ValueError, match="requires activated"):
            guard.trusted_context(environment, SHA, event=published())


@pytest.mark.parametrize(("key", "value"), [("draft", True), ("prerelease", True), ("tag_name", "v0.7.5")])
def test_publisher_rejects_unstable_or_wrong_release_event(key, value):
    event = published()
    event["release"][key] = value
    with pytest.raises(ValueError, match="exact stable published"):
        guard.trusted_context(context(), SHA, event=event)


def test_source_a_release_created_during_push_b_publishes_only_from_event_a(monkeypatch, tmp_path):
    main_sha = "b" * 40
    calls = []
    monkeypatch.setattr(guard, "stable_release", lambda version, source_sha=None: source_sha or "c" * 40)
    monkeypatch.setattr(guard, "api", lambda path: {"protected": True, "commit": {"sha": main_sha}})

    def command(*args):
        calls.append(args)
        return SHA if args == ("git", "rev-parse", "HEAD") else ""

    monkeypatch.setattr(guard, "command", command)
    monkeypatch.chdir(tmp_path)
    manifest = tmp_path / ".release-please-manifest.json"
    manifest.write_text('{".": "0.7.3"}')
    with pytest.raises(ValueError, match="differs from the release manifest"):
        guard.prepare_release(context(), published())
    manifest.write_text('{".": "0.7.4"}')
    identity = guard.prepare_release(context(), published())
    assert identity == {"sha": SHA, "tag_name": "v0.7.4", "version": "0.7.4"}
    assert ("git", "merge-base", "--is-ancestor", SHA, "FETCH_HEAD") in calls
    guard.trusted_context(context(), SHA, event=published())
    push_b = {**context(), "GITHUB_EVENT_NAME": "push", "GITHUB_REF": "refs/heads/main", "GITHUB_SHA": main_sha}
    with pytest.raises(ValueError, match="original workflow SHA"):
        guard.trusted_context(push_b, SHA, event=published())
    with pytest.raises(ValueError, match="exact stable published"):
        guard.trusted_context(push_b, main_sha, event=published())


def test_tag_protection_is_not_a_substitute_for_protected_main(monkeypatch):
    monkeypatch.setattr(guard, "api", lambda path: {"protected": False})
    with pytest.raises(ValueError, match="independently verified protected main"):
        guard.protected_main_ancestor(SHA)


def test_non_main_ancestor_is_rejected_even_with_protected_tag(monkeypatch):
    monkeypatch.setattr(guard, "api", lambda path: {"protected": True})

    def command(*args):
        if "merge-base" in args:
            raise subprocess.CalledProcessError(1, args)
        return ""

    monkeypatch.setattr(guard, "command", command)
    with pytest.raises(subprocess.CalledProcessError):
        guard.protected_main_ancestor(SHA)


def test_original_authoring_run_is_not_recovery_evidence():
    jobs = [
        {"id": 0, "name": "release-please", "conclusion": "success"},
        {"id": 1, "name": "python-publish", "conclusion": "failure"},
    ]
    with pytest.raises(ValueError, match="original prepare"):
        recovery.selected_jobs(jobs, "all")


def test_seed_checks_fixed_real_release_and_commit(monkeypatch):
    calls = []

    def api(path):
        calls.append(path)
        return (
            {"tag_name": "v0.7.3", "draft": False, "prerelease": False}
            if path.startswith("releases/")
            else {"object": {"sha": SHA, "type": "commit"}}
        )

    monkeypatch.setattr(guard, "api", api)
    monkeypatch.setattr(guard, "command", lambda *args: SHA if args[1] == "rev-parse" else "")
    assert guard.stable_release(guard.SEED_VERSION) == SHA
    assert calls == ["releases/tags/v0.7.3", "git/ref/tags/v0.7.3"]


def test_seed_manifest_is_not_a_new_publication_candidate():
    assert guard.seed_manifest({".": "0.7.3"}) is True
    assert guard.seed_manifest({".": "0.7.4"}) is False
    with pytest.raises(ValueError, match="below"):
        guard.seed_manifest({".": "0.7.2"})
    with pytest.raises(ValueError, match="one coordinated"):
        guard.seed_manifest({".": "0.7.3", "other": "0.7.4"})


def test_seed_requires_actual_tag_ancestry_in_a_controlled_repository(tmp_path, monkeypatch):
    def command(*args):
        return subprocess.check_output(args, cwd=tmp_path, text=True, stderr=subprocess.DEVNULL).strip()  # noqa: S603

    command("git", "init", "-b", "main")
    command("git", "config", "user.name", "Release test")
    command("git", "config", "user.email", "release-test@example.invalid")
    command("git", "config", "commit.gpgsign", "false")
    command("git", "config", "core.hooksPath", "/dev/null")
    command("git", "commit", "--allow-empty", "-m", "test seed")
    command("git", "-c", "tag.gpgsign=false", "tag", "v0.7.3")
    source = command("git", "rev-parse", "HEAD")
    command("git", "remote", "add", "origin", str(tmp_path))
    command("git", "commit", "--allow-empty", "-m", "after seed")
    monkeypatch.setattr(guard, "command", command)
    monkeypatch.setattr(
        guard,
        "api",
        lambda path: (
            {"tag_name": "v0.7.3", "draft": False, "prerelease": False}
            if path.startswith("releases/")
            else {"object": {"sha": source, "type": "commit"}}
        ),
    )
    assert guard.stable_release("0.7.3") == source
    with pytest.raises(ValueError, match="original release SHA"):
        guard.stable_release("0.7.3", "b" * 40)
    command("git", "checkout", "--orphan", "unrelated")
    command("git", "commit", "--allow-empty", "-m", "unrelated")
    with pytest.raises(subprocess.CalledProcessError):
        guard.stable_release("0.7.3")


@pytest.mark.parametrize(
    "release",
    [
        {},
        {"tag_name": "v0.7.3", "draft": True, "prerelease": False},
        {"tag_name": "v0.7.3", "draft": False, "prerelease": True},
        {"tag_name": "v0.7.2", "draft": False, "prerelease": False},
    ],
)
def test_missing_or_unstable_seed_cannot_bootstrap(monkeypatch, release):
    monkeypatch.setattr(guard, "api", lambda path: release)
    with pytest.raises(ValueError, match="genuine stable GitHub Release"):
        guard.stable_release(guard.SEED_VERSION)


def run_record():
    return {
        "id": 123,
        "event": "release",
        "head_branch": "v0.7.4",
        "head_sha": SHA,
        "path": ".github/workflows/release.yml",
        "status": "completed",
        "conclusion": "failure",
        "repository": {"full_name": "superlinked/sie"},
        "head_repository": {"full_name": "superlinked/sie"},
        "created_at": (NOW - timedelta(days=1)).isoformat(),
    }


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("id", 999, "original run must be the completed release.yml release event for the exact tag and SHA"),
        (
            "event",
            "workflow_dispatch",
            "original run must be the completed release.yml release event for the exact tag and SHA",
        ),
        (
            "head_branch",
            "main",
            "original run must be the completed release.yml release event for the exact tag and SHA",
        ),
        (
            "head_branch",
            "v0.7.5",
            "original run must be the completed release.yml release event for the exact tag and SHA",
        ),
        (
            "head_sha",
            "b" * 40,
            "original run must be the completed release.yml release event for the exact tag and SHA",
        ),
        (
            "path",
            ".github/workflows/other.yml",
            "original run must be the completed release.yml release event for the exact tag and SHA",
        ),
        (
            "status",
            "in_progress",
            "original run must be the completed release.yml release event for the exact tag and SHA",
        ),
        ("conclusion", "success", "successful releases do not need recovery"),
        (
            "repository",
            {"full_name": "someone/fork"},
            "original run must belong to the public repository, not a fork",
        ),
        (
            "head_repository",
            {"full_name": "someone/fork"},
            "original run must belong to the public repository, not a fork",
        ),
        (
            "created_at",
            (NOW - timedelta(days=30)).isoformat(),
            "original run is outside GitHub's 30-day rerun window",
        ),
        (
            "created_at",
            (NOW + timedelta(days=1)).isoformat(),
            "original run is outside GitHub's 30-day rerun window",
        ),
    ],
)
def test_recovery_cannot_change_original_provenance(key, value, message):
    recovery.validate_run(run_record(), original_run=123, source_sha=SHA, tag_name="v0.7.4", now=NOW)
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        recovery.validate_run(
            {**run_record(), key: value}, original_run=123, source_sha=SHA, tag_name="v0.7.4", now=NOW
        )


def test_failed_publisher_matrix_can_resume_after_all_images_are_retained():
    jobs = [
        {"id": 1, "name": "prepare", "conclusion": "success"},
        {"id": 2, "name": "artifacts-ready", "conclusion": "success"},
        {"id": 3, "name": "docker / matrix", "conclusion": "failure"},
        {"id": 4, "name": "docker / push-server (cpu, default)", "conclusion": "skipped"},
        {"id": 5, "name": "docker-build / build-service (sie-server-rust)", "conclusion": "success"},
    ]
    assert recovery.retry_endpoint(jobs, "docker", 123) == "actions/jobs/3/rerun"


def artifact():
    return {
        "name": "python-distributions",
        "workflow_run": {"id": 123, "head_sha": SHA, "head_branch": "v0.7.4"},
        "expired": False,
        "expires_at": (NOW + timedelta(days=1)).isoformat(),
        "digest": "sha256:" + "b" * 64,
        "size_in_bytes": 500,
    }


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("name", "wrong", "missing or ambiguous original archive: python-distributions"),
        ("expired", True, "original archive has expired: python-distributions"),
        ("expires_at", NOW.isoformat(), "original archive has expired: python-distributions"),
        ("digest", "", "original archive has no immutable digest: python-distributions"),
        ("size_in_bytes", 0, "original archive has no immutable digest: python-distributions"),
        (
            "workflow_run",
            {"id": 999, "head_sha": SHA, "head_branch": "v0.7.4"},
            "archive is not bound to the original release run: python-distributions",
        ),
        (
            "workflow_run",
            {"id": 123, "head_sha": "b" * 40, "head_branch": "v0.7.4"},
            "archive is not bound to the original release run: python-distributions",
        ),
    ],
)
def test_recovery_rejects_missing_expired_or_unbound_archives(key, value, message):
    kwargs = {"original_run": 123, "source_sha": SHA, "tag_name": "v0.7.4", "now": NOW}
    recovery.validate_artifacts([artifact()], {"python-distributions"}, **kwargs)
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        recovery.validate_artifacts([{**artifact(), key: value}], {"python-distributions"}, **kwargs)


def test_retry_selector_only_reruns_failed_original_jobs():
    jobs = [
        {"id": 0, "name": "prepare", "conclusion": "success"},
        {"id": 1, "name": "python-publish", "conclusion": "failure"},
        {"id": 2, "name": "npm-publish", "conclusion": "success"},
        {"id": 3, "name": "docker / push-server", "conclusion": "failure"},
        {"id": 4, "name": "docker / push-index", "conclusion": "failure"},
    ]
    assert recovery.selected_jobs(jobs, "python") == [1]
    assert recovery.selected_jobs(jobs, "docker") == [3, 4]
    assert recovery.selected_jobs(jobs, "all") == [1, 3, 4]
    message = "no failed original family jobs to rerun; skipped-only publication requires operator diagnosis"
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        recovery.selected_jobs(jobs, "npm")


@pytest.mark.parametrize("include_embedding", [False, True])
def test_archive_recovery_uses_the_original_releases_matrix(monkeypatch, include_embedding):
    source_sha = SHA if include_embedding else "b" * 40
    monkeypatch.setenv("GITHUB_SHA", "c" * 40)
    matrix = json.loads((Path(__file__).resolve().parents[3] / ".github/release-matrix.json").read_text())
    if not include_embedding:
        matrix["include"] = [entry for entry in matrix["include"] if entry["bundle"] != "sglang-embedding"]
    calls = []

    def command(*args):
        calls.append(args)
        return json.dumps(matrix)

    monkeypatch.setattr(recovery, "command", command)
    images = recovery.artifact_names("docker", "0.7.4", source_sha=source_sha)
    assert len(images) == (21 if include_embedding else 20)
    assert ("docker-server-cuda12-sglang-embedding-0.7.4" in images) is include_embedding
    assert {"docker-server-cpu-default-amd64-0.7.4", "docker-server-cpu-default-arm64-0.7.4"} <= images
    assert "docker-server-cpu-default-0.7.4" not in images
    assert {name for name in images if "cpu-sglang" in name} == {"docker-server-cpu-sglang-0.7.4"}
    assert calls == [("git", "show", f"{source_sha}:.github/release-matrix.json")]
    archives = [
        {**artifact(), "name": name, "workflow_run": {"id": 123, "head_sha": source_sha, "head_branch": "v0.7.4"}}
        for name in images
    ]
    kwargs = {"original_run": 123, "source_sha": source_sha, "tag_name": "v0.7.4", "now": NOW}
    recovery.validate_artifacts(archives, images, **kwargs)
    if include_embedding:
        archives = [archive for archive in archives if "sglang-embedding" not in archive["name"]]
        with pytest.raises(
            ValueError, match="missing or ambiguous original archive: docker-server-cuda12-sglang-embedding"
        ):
            recovery.validate_artifacts(archives, images, **kwargs)


def test_archive_recovery_keeps_single_architecture_names_of_an_older_release(monkeypatch):
    matrix = json.loads((Path(__file__).resolve().parents[3] / ".github/release-matrix.json").read_text())
    del matrix["architectures"], matrix["amd64_only"]
    monkeypatch.setattr(recovery, "command", lambda *_args: json.dumps(matrix))
    images = recovery.artifact_names("docker", "0.7.4", source_sha=SHA)
    assert len(images) == 18
    assert "docker-server-cpu-default-0.7.4" in images


@pytest.mark.parametrize("family", ["python", "npm", "helm", "audio", "native", "sbom"])
def test_non_docker_recovery_does_not_read_the_docker_matrix(monkeypatch, family):
    monkeypatch.setattr(recovery, "command", lambda *_args: pytest.fail("must not read Docker matrix"))
    assert len(recovery.artifact_names(family, "0.7.4")) == 1


def test_recovery_of_an_older_release_does_not_ask_for_an_sbom(monkeypatch):
    monkeypatch.setattr(recovery, "command", lambda *_args: "")
    assert recovery.families_at(SHA) == ("python", "npm", "docker", "helm", "audio", "native")
    monkeypatch.setattr(recovery, "command", lambda *_args: ".github/workflows/publish-sbom.yml")
    assert recovery.families_at(SHA) == recovery.FAMILIES


@pytest.mark.parametrize("source_sha", [None, "", "HEAD", "main", "a" * 39, "A" * 40, "--all"])
def test_docker_recovery_rejects_unpinned_source_before_reading_git(monkeypatch, source_sha):
    monkeypatch.setattr(recovery, "command", lambda *_args: pytest.fail("must reject before reading Git"))
    with pytest.raises(ValueError, match="original full source SHA"):
        recovery.artifact_names("docker", "0.7.4", source_sha=source_sha)


@pytest.mark.parametrize(
    "matrix",
    [
        None,
        {},
        {"platforms": [], "bundles": ["default"]},
        {"platforms": "cuda12", "bundles": ["default"]},
        {"platforms": ["cuda12"], "bundles": ["default"], "include": None},
        {"platforms": ["cuda12"], "bundles": ["default", "default"]},
        {"platforms": ["cuda12"], "bundles": ["../escape"]},
        {"platforms": [None], "bundles": ["default"]},
        {"platforms": ["cuda12"], "bundles": ["default"], "exclude": []},
        {"platforms": ["cpu"], "bundles": ["default"], "architectures": ["arm64"]},
        {"platforms": ["cpu"], "bundles": ["default"], "architectures": {"cpu": []}},
        {"platforms": ["cpu"], "bundles": ["default"], "architectures": {"cpu": ["../arm64"]}},
        {"platforms": ["cpu"], "bundles": ["default"], "amd64_only": ["cpu-default"]},
        {
            "platforms": ["cpu"],
            "bundles": ["default"],
            "architectures": {"cpu": ["amd64", "arm64"]},
            "amd64_only": "cpu-default",
        },
        {
            "platforms": ["cpu", "cuda12"],
            "bundles": ["default"],
            "architectures": {"cpu": ["amd64", "arm64"]},
            "amd64_only": ["cuda12-default"],
        },
        {"platforms": ["cuda12"], "bundles": ["default"], "include": [{}]},
        {
            "platforms": ["cuda12"],
            "bundles": ["default"],
            "include": [{"platform": "cuda12", "bundle": "default"}],
        },
    ],
)
def test_docker_recovery_rejects_malformed_original_matrix(monkeypatch, matrix):
    monkeypatch.setattr(recovery, "command", lambda *_args: json.dumps(matrix))
    with pytest.raises(ValueError, match="original release"):
        recovery.artifact_names("docker", "0.7.4", source_sha=SHA)


def test_docker_recovery_never_substitutes_todays_matrix_when_the_original_is_missing(monkeypatch):
    def missing(*args):
        raise subprocess.CalledProcessError(128, args)

    monkeypatch.setattr(recovery, "command", missing)
    with pytest.raises(subprocess.CalledProcessError):
        recovery.artifact_names("docker", "0.7.4", source_sha=SHA)


def test_retry_never_replays_prepare_or_only_completion():
    jobs = [
        {"id": 0, "name": "prepare", "conclusion": "success"},
        {"id": 1, "name": "complete", "conclusion": "failure"},
        {"id": 2, "name": "python-publish", "conclusion": "skipped"},
    ]
    with pytest.raises(ValueError, match="skipped-only"):
        recovery.selected_jobs(jobs, "all")
    jobs[0]["conclusion"] = "failure"
    with pytest.raises(ValueError, match="must not be rerun"):
        recovery.selected_jobs(jobs, "all")


def test_retry_only_makes_one_api_call_for_matrix_failures():
    jobs = [
        {"id": 0, "name": "prepare", "conclusion": "success"},
        {"id": 1, "name": "docker / push-server (cpu)", "conclusion": "failure"},
        {"id": 2, "name": "docker / push-service (gateway)", "conclusion": "failure"},
        {"id": 3, "name": "docker / complete", "conclusion": "failure"},
    ]
    assert recovery.retry_endpoint(jobs, "docker", 123) == "actions/runs/123/rerun-failed-jobs"
    jobs.append({"id": 4, "name": "npm-publish", "conclusion": "failure"})
    with pytest.raises(ValueError, match="other failed jobs"):
        recovery.retry_endpoint(jobs, "docker", 123)
    assert recovery.retry_endpoint(jobs, "npm", 123) == "actions/jobs/4/rerun"
    assert recovery.retry_endpoint(jobs, "all", 123) == "actions/runs/123/rerun-failed-jobs"


def test_failed_builders_and_skipped_publisher_completion_are_not_recovery():
    jobs = [
        {"id": 0, "name": "prepare", "conclusion": "success"},
        {"id": 1, "name": "docker / complete", "conclusion": "failure"},
        {"id": 2, "name": "docker / publish", "conclusion": "skipped"},
    ]
    with pytest.raises(ValueError, match="skipped-only"):
        recovery.retry_endpoint(jobs, "all", 123)
    jobs += [
        {"id": 3, "name": "python / build", "conclusion": "failure"},
        {"id": 4, "name": "npm-publish", "conclusion": "failure"},
    ]
    with pytest.raises(ValueError, match="failed builders"):
        recovery.retry_endpoint(jobs, "all", 123)
