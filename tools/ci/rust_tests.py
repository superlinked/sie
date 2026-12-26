"""Run functional Rust tests with mandatory local JetStream coverage."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

SUITES = {
    "workspace": ["test", "--locked", "--workspace"],
    "sidecar-cloud-storage": ["test", "--locked", "-p", "sie-server-sidecar", "--features", "cloud-storage"],
    "candle": ["test", "--locked", "--manifest-path", "packages/sie_server_rust/Cargo.toml"],
}


def wait_for_ports(directory: Path, process: subprocess.Popen, timeout: float = 30) -> dict[str, list[str]]:
    """Return the URLs that a nats-server with ``--ports_file_dir directory`` reports once it listens.

    The server picks its ports itself: a port picked here could be taken before the server binds it.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("NATS exited before it reported its ports")
        for ports in directory.glob("*.ports"):
            with contextlib.suppress(ValueError):  # The file may be half written.
                return json.loads(ports.read_text())
        time.sleep(0.05)
    raise RuntimeError("NATS did not report its ports")


def wait_for_jetstream(url: str, process: subprocess.Popen, timeout: float = 30) -> None:
    # The server is local, so HTTP_PROXY must not apply.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("NATS exited before JetStream became ready")
        try:
            with opener.open(url, timeout=1) as response:
                if "streams" in json.load(response):
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.2)
    raise RuntimeError("Mandatory JetStream broker did not become ready")


def main(suites: tuple[str, ...] = ()) -> None:
    """Run the named suites, or every suite when none is named."""
    unknown = sorted(set(suites) - set(SUITES))
    if unknown:
        raise ValueError(f"Unknown Rust test suites: {', '.join(unknown)}")
    if shutil.which("nats-server") is None:
        raise RuntimeError("nats-server is required; run mise install")
    if shutil.which("mise") is None:
        raise RuntimeError("mise is required by the sidecar integration harness")
    logs = Path(".cache/ci-logs")
    logs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sie-ci-nats-") as storage, (logs / "nats.log").open("w") as log:
        process = subprocess.Popen(
            [
                "nats-server",
                "-js",
                "-a",
                "127.0.0.1",
                "-p",
                "-1",
                "-m",
                "-1",
                "--ports_file_dir",
                storage,
                "-sd",
                storage,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            ports = wait_for_ports(Path(storage), process)
            jetstream = f"{ports['monitoring'][0]}/jsz"
            wait_for_jetstream(jetstream, process)
            env = {**os.environ, "NATS_URL": ports["nats"][0], "SIE_RUN_NATS_PUBLISHER_TEST": "1"}
            for key in tuple(env):
                if "BENCHMARK" in key:
                    env.pop(key)
            for suite in suites or SUITES:
                subprocess.run(["cargo", *SUITES[suite]], env=env, check=True, timeout=2700)
                wait_for_jetstream(jetstream, process)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]))
