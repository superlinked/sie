from __future__ import annotations

import subprocess

import pytest

from tools.ci import latest_clients


class _Run:
    """Stands in for ``subprocess.run``: times out on commands whose program or argument contains ``stall``."""

    def __init__(self, stall: str) -> None:
        self.stall = stall
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        if any(self.stall in part for part in command):
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 0)


@pytest.mark.parametrize(
    ("stall", "failed", "node_ran"),
    [
        ("latest_anthropic.py", ["Python anthropic"], True),
        ("@anthropic-ai/sdk@latest", ["npm @anthropic-ai/sdk"], False),
        ("latest_anthropic.mjs", ["npm @anthropic-ai/sdk"], True),
    ],
)
def test_a_probe_that_times_out_fails_its_client_and_the_others_still_run(
    monkeypatch: pytest.MonkeyPatch, stall: str, failed: list[str], node_ran: bool
) -> None:
    run = _Run(stall)
    monkeypatch.setattr(latest_clients.subprocess, "run", run)

    assert latest_clients.failed_clients("http://127.0.0.1:1") == failed
    programs = [command[3] if command[0] == "mise" else command[0] for command in run.commands]
    assert programs == ["uv", "npm", "node"] if node_ran else ["uv", "npm"]


def test_every_probe_passing_fails_no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(latest_clients.subprocess, "run", _Run("nothing stalls"))

    assert latest_clients.failed_clients("http://127.0.0.1:1") == []
