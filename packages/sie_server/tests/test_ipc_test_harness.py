from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import tempfile

_WRAPPER = """
import subprocess
import sys

subprocess.run([sys.executable, "-m", "sie_server._ipc_test_harness", "--socket", sys.argv[1]], check=False)
"""


def test_harness_exits_when_its_parent_is_killed() -> None:
    # pytest's tmp_path can exceed the AF_UNIX path limit.
    with tempfile.TemporaryDirectory(prefix="sie-ipc-", dir="/tmp") as directory:
        wrapper = subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", _WRAPPER, f"{directory}/ipc.sock"],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            assert wrapper.stdout is not None
            assert wrapper.stdout.readline().startswith("HARNESS_READY")

            wrapper.kill()

            # The harness inherited this pipe, so it reaches EOF only once the harness has exited.
            wrapper.communicate(timeout=15)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(wrapper.pid, signal.SIGKILL)
            wrapper.wait()
