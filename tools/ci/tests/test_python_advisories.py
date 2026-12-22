from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("python_advisories", ROOT / "tools/ci/python_advisories.py")
assert SPEC is not None
assert SPEC.loader is not None
advisories = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(advisories)

PACKAGES = {("demo", "1.0"): ["uv.lock"], ("other", "2.0"): ["uv.lock"]}


def test_only_unexplained_critical_and_high_advisories_fail():
    findings = {("demo", "1.0"): {"GHSA-a": "CRITICAL", "GHSA-b": "HIGH", "GHSA-c": "MODERATE"}, ("other", "2.0"): {}}
    problems = advisories.evaluate(PACKAGES, findings, {("GHSA-a", "demo"): "not reachable"})
    assert problems == ["HIGH GHSA-b demo 1.0 in uv.lock"]


def test_an_entry_covers_one_package_and_goes_stale_when_unused():
    findings = {("demo", "1.0"): {}, ("other", "2.0"): {"GHSA-a": "HIGH"}}
    problems = advisories.evaluate(PACKAGES, findings, {("GHSA-a", "demo"): "not reachable"})
    assert problems == ["HIGH GHSA-a other 2.0 in uv.lock", "stale ignore entry: GHSA-a demo"]


@pytest.mark.parametrize(
    "entry",
    [
        'ids = ["GHSA-a"]\npackages = ["demo"]',
        'ids = ["GHSA-a"]\npackages = ["demo"]\nreason = " "',
        'ids = []\npackages = ["demo"]\nreason = "r"',
        'ids = ["GHSA-a"]\nreason = "r"',
    ],
)
def test_an_entry_without_a_reason_or_a_scope_is_refused(tmp_path, entry):
    policy = tmp_path / "policy.toml"
    policy.write_text(f"[[ignore]]\n{entry}\n")
    with pytest.raises(ValueError, match="needs ids, packages and a reason"):
        advisories.read_policy(policy)


def test_the_committed_policy_and_every_image_lock_are_read():
    paths = advisories.lock_paths(ROOT)
    assert len(paths) == 1 + len(list((ROOT / "packages/sie_server/bundle-locks").glob("*/manifest.json")))
    packages = advisories.locked_packages(paths, ROOT)
    assert any(name == "torch" and "+" not in version for name, version in packages)
    assert not any(name == "sie-server" for name, _version in packages)
    names = {name for name, _version in packages}
    assert {name for _advisory, name in advisories.read_policy(ROOT / advisories.POLICY)} <= names


def test_a_partial_or_short_answer_is_not_a_clean_result(monkeypatch):
    monkeypatch.setattr(advisories, "request", lambda *_: {"results": [{"next_page_token": "x"}]})
    with pytest.raises(ValueError, match="partial result"):
        advisories.fetch_findings([("demo", "1.0")])
    monkeypatch.setattr(advisories, "request", lambda *_: {"results": []})
    with pytest.raises(ValueError, match="different number"):
        advisories.fetch_findings([("demo", "1.0")])
