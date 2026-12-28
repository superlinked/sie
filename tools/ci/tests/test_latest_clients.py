from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from tools.ci import latest_clients

WORKFLOW = Path(__file__).resolve().parents[3] / ".github/workflows/latest-clients.yml"
# Checkout, toolchain, sync, server start and warm-up, before the first probe.
SETUP_ALLOWANCE_S = 10 * 60


class _Run:
    """Stands in for ``run_in_own_group``: times out on commands whose program or argument contains ``stall``."""

    def __init__(self, stall: str) -> None:
        self.stall = stall
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], cwd: Path | None = None) -> int:
        self.commands.append(command)
        if any(self.stall in part for part in command):
            raise subprocess.TimeoutExpired(command, latest_clients.TIMEOUT_S)
        return 0


@pytest.mark.parametrize(
    ("stall", "failed", "node_ran"),
    [
        ("latest_anthropic.py", ["Python anthropic"], True),
        ("@anthropic-ai/sdk@latest", ["npm @anthropic-ai/sdk"], False),
        ("latest_anthropic.mjs", ["npm @anthropic-ai/sdk"], True),
        ("latest_openai.py", ["Python openai"], True),
    ],
)
def test_a_probe_that_times_out_fails_its_client_and_the_others_still_run(
    monkeypatch: pytest.MonkeyPatch, stall: str, failed: list[str], node_ran: bool
) -> None:
    run = _Run(stall)
    monkeypatch.setattr(latest_clients, "run_in_own_group", run)

    assert latest_clients.failed_clients("http://127.0.0.1:1") == failed
    programs = [command[3] if command[0] == "mise" else command[0] for command in run.commands]
    anthropic = ["uv", "npm", "node"] if node_ran else ["uv", "npm"]
    expected = [*anthropic, "uv", "npm", "node"] if "anthropic" in stall else ["uv", "npm", "node"] * 2
    assert programs == expected


def test_every_probe_passing_fails_no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(latest_clients, "run_in_own_group", _Run("nothing stalls"))

    assert latest_clients.failed_clients("http://127.0.0.1:1") == []


def test_every_probe_can_time_out_within_the_job_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run("nothing stalls")
    monkeypatch.setattr(latest_clients, "run_in_own_group", run)
    latest_clients.failed_clients("http://127.0.0.1:1")
    job_limit_s = yaml.safe_load(WORKFLOW.read_text())["jobs"]["clients"]["timeout-minutes"] * 60

    assert len(run.commands) * latest_clients.TIMEOUT_S + SETUP_ALLOWANCE_S <= job_limit_s


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat").read_text()
    except ProcessLookupError:
        # Reaped before kill(), or since the stat file was opened.
        return False
    except FileNotFoundError:
        # Reaped since kill() answered, unless the system has no /proc to read.
        return not Path("/proc").is_dir()
    # A killed process stays a zombie until its new parent reaps it, and shows as dead while it is reaped.
    return stat.rsplit(")", 1)[1].split()[0] not in ("Z", "X")


@pytest.mark.parametrize(("state", "alive"), [("S", True), ("Z", False), ("X", False), (None, False)])
def test_alive_reads_a_zombie_and_a_process_being_reaped_as_dead(
    monkeypatch: pytest.MonkeyPatch, state: str | None, alive: bool
) -> None:
    # While its parent reaps a zombie, kill() still finds the pid and /proc shows it as "X (dead)".
    # Once it is reaped, a stat file that is already open fails to read.
    def read_text(path: Path) -> str:
        if state is None:
            raise ProcessLookupError
        return f"42 (python -c) {state} 1 42 42 0 -1"

    monkeypatch.setattr(os, "kill", lambda pid, signal: None)
    monkeypatch.setattr(Path, "read_text", read_text)

    assert _alive(42) is alive


def test_a_timeout_kills_the_probe_and_every_process_it_started(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    start_grandchild = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "open(sys.argv[1], 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )

    with pytest.raises(subprocess.TimeoutExpired):
        latest_clients.run_in_own_group([sys.executable, "-c", start_grandchild, str(pid_file)], timeout=3)

    grandchild = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while _alive(grandchild) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(grandchild)
