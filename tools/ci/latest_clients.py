"""Replay a call and a stream on /v1/messages with the newest published Anthropic clients against sie-server.

A client release can change what it sends, for example its ``anthropic-version``, and break every first call. The
server runs the weightless fake bundle on CPU. The Python client is installed in a fresh environment and the npm
client in a temporary directory, each at its newest version on the day of the run. Both run even if one fails.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from sie_sdk import SIEClient

from tools.ci.live_sdk import free_port, wait_for_api

MODEL = "sie-fake"
HERE = Path(__file__).resolve().parent
LOGS = Path(".cache/ci-logs")
TIMEOUT_S = 600


def python_client(url: str) -> list[str]:
    return [
        "uv",
        "run",
        "--no-project",
        "--isolated",
        "--refresh-package",
        "anthropic",
        "--with",
        "anthropic",
        "python",
        str(HERE / "latest_anthropic.py"),
        url,
        MODEL,
    ]


def run_in_own_group(command: list[str], cwd: Path | None = None, timeout: float = TIMEOUT_S) -> int:
    """Run ``command`` in its own process group and return its exit status.

    On a timeout the whole group is killed, then ``TimeoutExpired`` is raised. ``uv run`` starts Python as a child,
    and killing only ``uv`` would leave that child running.
    """
    process = subprocess.Popen(command, cwd=cwd, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise


def succeeds(command: list[str], cwd: Path | None = None) -> bool:
    """Run one probe step. A step that runs past ``TIMEOUT_S`` fails, and the next probe still runs."""
    try:
        return run_in_own_group(command, cwd) == 0
    except subprocess.TimeoutExpired:
        print(f"Timed out after {TIMEOUT_S} s: {' '.join(command)}", file=sys.stderr)
        return False


def npm_client_succeeds(url: str) -> bool:
    with tempfile.TemporaryDirectory(prefix="sie-latest-npm-") as directory:
        root = Path(directory)
        (root / "package.json").write_text(json.dumps({"private": True, "type": "module"}))
        shutil.copy(HERE / "latest_anthropic.mjs", root)
        install = ["mise", "exec", "--", "npm", "install", "--ignore-scripts", "--no-audit", "--no-fund"]
        node = ["mise", "exec", "--", "node", "latest_anthropic.mjs", url, MODEL]
        return succeeds([*install, "@anthropic-ai/sdk@latest"], root) and succeeds(node, root)


def failed_clients(url: str) -> list[str]:
    """Run every client probe, each even if another failed, and name the clients that failed."""
    failed: list[str] = []
    if not succeeds(python_client(url)):
        failed.append("Python anthropic")
    if not npm_client_succeeds(url):
        failed.append("npm @anthropic-ai/sdk")
    return failed


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    failed: list[str] = []
    with (
        tempfile.TemporaryDirectory(prefix="sie-latest-", dir="/tmp") as runtime,
        (LOGS / "latest-clients.log").open("w") as log,
    ):
        env = {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "SIE_IPC_SOCKET_PATH": f"{runtime}/worker.sock",
            "SIE_TELEMETRY_DISABLED": "1",
            "HF_HUB_OFFLINE": "1",
            "SIE_FAKE_MEMORY_BUDGET": "4GiB",
        }
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "SIE_API_KEY", "SIE_GATEWAY_URL", "SIE_NATS_URL"):
            env.pop(key, None)
        serve = ["-m", "sie_server.cli", "serve", "--host", "127.0.0.1", "-p", str(port), "-d", "cpu", "-b", "fake"]
        process = subprocess.Popen(
            [sys.executable, *serve], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            wait_for_api(url, process)
            # The model loads on its first request. The clients run without retries, so load it first.
            with SIEClient(url, timeout_s=300) as client:
                client.generate(MODEL, "warm up", max_new_tokens=1)
            failed = failed_clients(url)
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            except ProcessLookupError:
                pass
    if failed:
        print(f"Failed against the newest clients: {', '.join(failed)}", file=sys.stderr)
        print((LOGS / "latest-clients.log").read_text()[-12000:], file=sys.stderr)
        return 1
    print("The newest Anthropic clients passed a call and a stream.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
