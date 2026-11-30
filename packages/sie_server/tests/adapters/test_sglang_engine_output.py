"""The SGLang engine's own output reaches the server log.

Each test launches a real short-lived Python child through the same launcher
the SGLang adapters use, so the engine's stdout and stderr travel the real path.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from sie_server.adapters.sglang import _server

_ENGINE_LOGGER = "sie_server.adapters.sglang._server.engine"


@pytest.fixture
def output_file() -> Iterator[tempfile._TemporaryFileWrapper]:
    handle = _server.open_output_log(prefix="sie_test_sglang_engine_")
    yield handle
    handle.close()
    Path(handle.name).unlink(missing_ok=True)


def _launch(script: str, output_file: tempfile._TemporaryFileWrapper) -> subprocess.Popen[bytes]:
    return _server.launch_sglang_server([sys.executable, "-c", script], device_indices=[0], output_file=output_file)


def _output_reader(process: subprocess.Popen[bytes]) -> threading.Thread:
    readers = [thread for thread in threading.enumerate() if thread.name == f"sglang-engine-output-{process.pid}"]
    assert len(readers) == 1, "the launcher must start one reader for the engine's output"
    return readers[0]


def _engine_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == _ENGINE_LOGGER]


def test_engine_stdout_and_stderr_reach_the_server_log(
    output_file: tempfile._TemporaryFileWrapper, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=_ENGINE_LOGGER)
    script = (
        "import sys\n"
        "print('engine says hello', flush=True)\n"
        "print('engine error: boom', file=sys.stderr, flush=True)\n"
        "sys.exit(3)\n"
    )

    process = _launch(script, output_file)
    assert process.wait(timeout=30) == 3
    reader = _output_reader(process)
    reader.join(timeout=10)

    assert not reader.is_alive()
    assert _engine_lines(caplog) == [
        f"SGLang engine pid={process.pid}: engine says hello",
        f"SGLang engine pid={process.pid}: engine error: boom",
    ]
    assert all(record.levelno == logging.INFO for record in caplog.records if record.name == _ENGINE_LOGGER)
    # The start-up failure report still reads the same output from the log file.
    assert "engine error: boom" in _server.read_subprocess_output_tail(output_file)


def test_output_reader_ends_when_the_engine_is_killed(
    output_file: tempfile._TemporaryFileWrapper, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=_ENGINE_LOGGER)
    script = "import time\nprint('engine up', flush=True)\ntime.sleep(600)\n"

    process = _launch(script, output_file)
    reader = _output_reader(process)
    deadline = time.monotonic() + 30
    while not _engine_lines(caplog) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert process.poll() is None, "the engine must still be running while its output is forwarded"
    _server.terminate_process(process)
    reader.join(timeout=10)

    assert not reader.is_alive()
    assert process.poll() is not None
    assert _engine_lines(caplog) == [f"SGLang engine pid={process.pid}: engine up"]


def test_a_chatty_engine_is_never_blocked_and_its_lines_stay_bounded(
    output_file: tempfile._TemporaryFileWrapper, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=_ENGINE_LOGGER)
    script = (
        "import sys\n"
        "sys.stdout.reconfigure(line_buffering=True)\n"
        "sys.stderr.reconfigure(line_buffering=True)\n"
        "for i in range(20000):\n"
        "    sys.stdout.write(f'out {i} ' + 'x' * 200 + '\\n')\n"
        "    sys.stderr.write(f'err {i} ' + 'y' * 200 + '\\n')\n"
        "sys.stdout.write('z' * 300000)\n"
        "sys.stdout.flush()\n"
        "print()\n"
        "print('last line', flush=True)\n"
    )

    process = _launch(script, output_file)
    assert process.wait(timeout=60) == 0
    reader = _output_reader(process)
    reader.join(timeout=30)

    assert not reader.is_alive()
    lines = _engine_lines(caplog)
    prefix = f"SGLang engine pid={process.pid}: "
    assert sum(line.startswith(prefix + "out ") for line in lines) == 20000
    assert sum(line.startswith(prefix + "err ") for line in lines) == 20000
    assert lines[-1] == prefix + "last line"
    unterminated = [line for line in lines if line.startswith(prefix + "z")]
    assert sum(len(line) - len(prefix) for line in unterminated) == 300000
    assert max(len(line) - len(prefix) for line in lines) <= _server.ENGINE_OUTPUT_MAX_LINE_BYTES
