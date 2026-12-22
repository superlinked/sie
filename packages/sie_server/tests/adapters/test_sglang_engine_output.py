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


@pytest.fixture
def readers(monkeypatch: pytest.MonkeyPatch) -> dict[int, list[threading.Thread]]:
    """Every reader the launcher starts, by engine pid, held from the moment it starts.

    A reader can drain the file and finish before the engine's exit is observed,
    so it cannot be looked up among the live threads afterwards.
    """
    started: dict[int, list[threading.Thread]] = {}
    follow = _server.follow_engine_output

    def recording_follow(process: subprocess.Popen[bytes], log_path: str) -> threading.Thread:
        reader = follow(process, log_path)
        started.setdefault(process.pid, []).append(reader)
        return reader

    monkeypatch.setattr(_server, "follow_engine_output", recording_follow)
    return started


def _launch(script: str, output_file: tempfile._TemporaryFileWrapper) -> subprocess.Popen[bytes]:
    return _server.launch_sglang_server([sys.executable, "-c", script], device_indices=[0], output_file=output_file)


def _output_reader(readers: dict[int, list[threading.Thread]], process: subprocess.Popen[bytes]) -> threading.Thread:
    started = readers.get(process.pid, [])
    assert len(started) == 1, "the launcher must start one reader for the engine's output"
    return started[0]


def _engine_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == _ENGINE_LOGGER]


def test_engine_stdout_and_stderr_reach_the_server_log(
    output_file: tempfile._TemporaryFileWrapper,
    readers: dict[int, list[threading.Thread]],
    caplog: pytest.LogCaptureFixture,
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
    reader = _output_reader(readers, process)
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
    output_file: tempfile._TemporaryFileWrapper,
    readers: dict[int, list[threading.Thread]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=_ENGINE_LOGGER)
    script = "import time\nprint('engine up', flush=True)\ntime.sleep(600)\n"

    process = _launch(script, output_file)
    reader = _output_reader(readers, process)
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
    output_file: tempfile._TemporaryFileWrapper,
    readers: dict[int, list[threading.Thread]],
    caplog: pytest.LogCaptureFixture,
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
    reader = _output_reader(readers, process)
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


def test_a_split_never_cuts_a_multibyte_character(
    output_file: tempfile._TemporaryFileWrapper,
    readers: dict[int, list[threading.Thread]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=_ENGINE_LOGGER)
    limit = _server.ENGINE_OUTPUT_MAX_LINE_BYTES
    # One record of limit - 1 ASCII bytes leaves the euro sign's three bytes
    # straddling the cap; the long line outgrows the read buffer, so it is cut
    # while still pending, at offsets that fall inside a character.
    euros = 2 * _server.ENGINE_OUTPUT_READ_BYTES // 3
    script = (
        "import sys\n"
        f"sys.stdout.buffer.write(b'a' * {limit - 1} + '\\u20ac\\n'.encode())\n"
        f"sys.stdout.buffer.write(('\\u20ac' * {euros} + '\\n').encode())\n"
        "sys.stdout.buffer.write(b'bad \\xff byte\\n')\n"
        "sys.stdout.flush()\n"
    )

    process = _launch(script, output_file)
    assert process.wait(timeout=30) == 0
    reader = _output_reader(readers, process)
    reader.join(timeout=10)

    assert not reader.is_alive()
    prefix = f"SGLang engine pid={process.pid}: "
    texts = [line.removeprefix(prefix) for line in _engine_lines(caplog)]
    assert texts[:2] == ["a" * (limit - 1), "\u20ac"]
    assert "".join(texts[2:-1]) == "\u20ac" * euros
    assert len(texts) > 4, "the long line must be split into several records"
    assert texts[-1] == "bad \ufffd byte"
    assert all(len(text.encode()) <= limit for text in texts)


_MIXED_UNIT = "\u00e9".encode() + b"\xff" + "\u20ac".encode() + b"\xfe" + "\U0001f600".encode() + b"a"


@pytest.mark.parametrize(
    ("unit", "count"),
    [
        pytest.param(b"\xff", _server.ENGINE_OUTPUT_MAX_LINE_BYTES, id="one-record-of-invalid-bytes"),
        pytest.param(b"\xff", 2 * _server.ENGINE_OUTPUT_READ_BYTES, id="invalid-bytes-cut-while-pending"),
        pytest.param(
            _MIXED_UNIT, 2 * _server.ENGINE_OUTPUT_READ_BYTES // len(_MIXED_UNIT), id="mixed-valid-and-invalid"
        ),
    ],
)
def test_the_byte_cap_holds_for_the_logged_text_after_replacement(
    unit: bytes,
    count: int,
    output_file: tempfile._TemporaryFileWrapper,
    readers: dict[int, list[threading.Thread]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=_ENGINE_LOGGER)
    limit = _server.ENGINE_OUTPUT_MAX_LINE_BYTES
    script = (
        f"import sys\nsys.stdout.buffer.write(bytes.fromhex({unit.hex()!r}) * {count} + b'\\n')\nsys.stdout.flush()\n"
    )

    process = _launch(script, output_file)
    assert process.wait(timeout=30) == 0
    reader = _output_reader(readers, process)
    reader.join(timeout=10)

    assert not reader.is_alive()
    prefix = f"SGLang engine pid={process.pid}: "
    texts = [line.removeprefix(prefix) for line in _engine_lines(caplog)]
    assert "".join(texts) == unit.decode("utf-8", errors="replace") * count
    assert all(len(text.encode()) <= limit for text in texts)
