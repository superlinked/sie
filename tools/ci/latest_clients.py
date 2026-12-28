"""Replay a call and a stream with the newest published Anthropic and OpenAI clients against sie-server.

A client release can change what it sends, for example its ``anthropic-version``, and break every first call. The
Anthropic clients use /v1/messages, the OpenAI clients /v1/chat/completions and /v1/responses. The server runs the
weightless fake bundle on CPU. Each Python client is installed in a fresh environment and each npm client in a
temporary directory, at its newest version on the day of the run. Every client runs even if another fails.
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

from tools.ci.live_sdk import wait_for_api, wait_for_url

MODEL = "sie-fake"
HERE = Path(__file__).resolve().parent
LOGS = Path(".cache/ci-logs")
TIMEOUT_S = 300
# (Python package, npm package, script name without its extension)
CLIENTS = (("anthropic", "@anthropic-ai/sdk", "latest_anthropic"), ("openai", "openai", "latest_openai"))


def python_client(url: str, package: str, script: str) -> list[str]:
    return [
        "uv",
        "run",
        "--no-project",
        "--isolated",
        "--refresh-package",
        package,
        "--with",
        package,
        "python",
        str(HERE / f"{script}.py"),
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


def npm_client_succeeds(url: str, package: str, script: str) -> bool:
    with tempfile.TemporaryDirectory(prefix="sie-latest-npm-") as directory:
        root = Path(directory)
        (root / "package.json").write_text(json.dumps({"private": True, "type": "module"}))
        shutil.copy(HERE / f"{script}.mjs", root)
        install = ["mise", "exec", "--", "npm", "install", "--ignore-scripts", "--no-audit", "--no-fund"]
        node = ["mise", "exec", "--", "node", f"{script}.mjs", url, MODEL]
        return succeeds([*install, f"{package}@latest"], root) and succeeds(node, root)


def failed_clients(url: str) -> list[str]:
    """Run every client probe, each even if another failed, and name the clients that failed."""
    failed: list[str] = []
    for python_package, npm_package, script in CLIENTS:
        if not succeeds(python_client(url, python_package, script)):
            failed.append(f"Python {python_package}")
        if not npm_client_succeeds(url, npm_package, script):
            failed.append(f"npm {npm_package}")
    return failed


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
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
        serve = ["-m", "sie_server.cli", "serve", "--host", "127.0.0.1", "-p", "0", "--log-level", "info"]
        process = subprocess.Popen(
            [sys.executable, *serve, "-d", "cpu", "-b", "fake"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            url = wait_for_url(LOGS / "latest-clients.log", process)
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
    print("The newest Anthropic and OpenAI clients passed every call and stream.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
