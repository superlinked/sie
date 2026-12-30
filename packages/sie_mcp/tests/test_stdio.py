"""``sie-mcp stdio`` as a coding agent runs it: a child process that speaks MCP over its pipes."""

import base64
import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import SimpleQueue
from typing import IO, Any

import anyio
import msgpack
import pytest
from anyio.abc import TaskGroup
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.lowlevel import Server
from mcp.shared.message import SessionMessage
from mcp.types import JSONRPCMessage
from sie_mcp.config import MCPConfig
from sie_mcp.server import build_server
from sie_mcp.stdio import serve

_KEY = "placeholder-key"
_HOST = "sie.example.invalid"
_TIMEOUT_S = 60
# Runs the command with any attempt to bind a socket turned into a failure.
_MAIN_WITHOUT_LISTENER = """
import sys

def refuse_bind(event, _args):
    if event == "socket.bind":
        raise RuntimeError("bound a socket")

sys.addaudithook(refuse_bind)
from sie_mcp.cli import main
main()
"""

_MAIN_THAT_FAILS = """
from sie_mcp import cli

def fail(config):
    raise RuntimeError("broken")

cli.run_stdio = fail
cli.main()
"""


class _FakeSIE:
    """SIE server that converts every document to the same markdown, once ``answer`` is set."""

    def __init__(self) -> None:
        self.received = threading.Event()
        self.answer = threading.Event()
        self.answer.set()
        self.authorizations: list[str | None] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                fake.authorizations.append(self.headers.get("Authorization"))
                fake.received.set()
                fake.answer.wait()
                body = msgpack.packb({"model": "docling", "items": [{"data": {"markdown": "# Memo\n\nPaid in full."}}]})
                self.send_response(200)
                self.send_header("Content-Type", "application/msgpack")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.answer.set()
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def fake_sie() -> Iterator[_FakeSIE]:
    with closing(_FakeSIE()) as fake:
        yield fake


def _env(**variables: str) -> dict[str, str]:
    """This environment without its SIE settings, plus ``variables``.

    Unbuffered, a stray ``print`` reaches the pipe at once and not only when a buffer fills.
    """
    inherited = {name: value for name, value in os.environ.items() if not name.startswith("SIE_")}
    return {**inherited, "PYTHONUNBUFFERED": "1", **variables}


_CALL = {
    "name": "docs_to_markdown",
    "arguments": {"document_base64": base64.b64encode(b"<h1>Memo</h1>").decode(), "filename": "memo.html"},
}


async def test_mcp_client_lists_and_calls_tools(fake_sie: _FakeSIE) -> None:
    unexpected: list[Any] = []

    async def record(message: Any) -> None:
        unexpected.append(message)

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "sie_mcp.cli", "stdio"],
        env=_env(SIE_BASE_URL=fake_sie.url, SIE_API_KEY=_KEY),
    )
    async with (
        stdio_client(server) as (read, write),
        ClientSession(read, write, message_handler=record) as session,
    ):
        await session.initialize()
        tools = {tool.name for tool in (await session.list_tools()).tools}
        result = await session.call_tool(**_CALL)

    assert {"docs_to_markdown", "extract_entities", "redact_pii"} <= tools
    assert not result.isError
    assert result.structuredContent is not None
    assert result.structuredContent["markdown"] == "# Memo\n\nPaid in full."
    assert fake_sie.authorizations == [f"Bearer {_KEY}"]
    # The client hands a stdout line that is no JSON-RPC message to the message handler.
    assert unexpected == []


_INITIALIZE = {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}


def _send(process: subprocess.Popen[str], **message: Any) -> None:
    assert process.stdin is not None
    process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    process.stdin.flush()


def _lines(stream: IO[str]) -> SimpleQueue[str]:
    """The lines of ``stream`` as a thread reads them, then an empty string. So no wait for one lasts forever."""
    lines: SimpleQueue[str] = SimpleQueue()

    def read() -> None:
        for line in stream:
            lines.put(line)
        lines.put("")

    threading.Thread(target=read, daemon=True).start()
    return lines


class _Child:
    """The command as a child process that has just been sent a tool call."""

    def __init__(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        assert process.stderr is not None
        self.process = process
        self.stdout = _lines(process.stdout)
        self._stderr = _lines(process.stderr)
        _send(process, id=1, method="initialize", params=_INITIALIZE)
        assert json.loads(self.stdout.get(timeout=_TIMEOUT_S))["id"] == 1
        _send(process, method="notifications/initialized")
        _send(process, id=2, method="tools/call", params=_CALL)

    def leave(self) -> tuple[list[str], str]:
        """Close stdin, and return the rest of stdout and all of stderr once the process has ended."""
        assert self.process.stdin is not None
        self.process.stdin.close()
        self.process.wait(_TIMEOUT_S)
        rest, logs = ([*iter(lambda: lines.get(timeout=_TIMEOUT_S), "")] for lines in (self.stdout, self._stderr))
        return rest, "".join(logs)


@contextmanager
def _calling(env: dict[str, str]) -> Iterator[_Child]:
    with subprocess.Popen(  # noqa: S603 - this interpreter and constant arguments
        [sys.executable, "-c", _MAIN_WITHOUT_LISTENER, "stdio", "--log-level", "debug"],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            yield _Child(process)
        finally:
            process.kill()


def test_stdout_holds_only_protocol_messages_and_the_process_ends_with_its_client(fake_sie: _FakeSIE) -> None:
    with _calling(_env(SIE_BASE_URL=fake_sie.url)) as child:
        answer = child.stdout.get(timeout=_TIMEOUT_S)
        rest, logs = child.leave()

    assert child.process.returncode == 0, logs
    assert "Paid in full." in answer
    for line in [answer, *rest]:
        JSONRPCMessage.model_validate_json(line)
    assert "sie-mcp connected to cluster at" in logs
    assert "Traceback" not in logs


def test_process_ends_when_its_client_leaves_during_a_call(fake_sie: _FakeSIE) -> None:
    fake_sie.answer.clear()
    with _calling(_env(SIE_BASE_URL=fake_sie.url)) as child:
        assert fake_sie.received.wait(_TIMEOUT_S)
        rest, logs = child.leave()

    assert not fake_sie.answer.is_set()
    assert child.process.returncode == 0, logs
    assert rest == []
    assert "Traceback" not in logs


def test_interrupt_ends_the_process_while_stdin_is_open(fake_sie: _FakeSIE) -> None:
    with _calling(_env(SIE_BASE_URL=fake_sie.url)) as child:
        child.process.send_signal(signal.SIGINT)
        assert child.process.wait(_TIMEOUT_S) == -signal.SIGINT


def _run(
    env: dict[str, str],
    *options: str,
    cwd: Path | None = None,
    stdin: str = "",
    program: tuple[str, str] = ("-m", "sie_mcp.cli"),
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - this interpreter and constant arguments
        [sys.executable, *program, "stdio", *options],
        env=env,
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
        check=False,
    )


def test_requests_sent_just_before_the_end_of_stdin_are_answered() -> None:
    ids = list(range(2, 22))
    messages: list[dict[str, Any]] = [
        {"id": 1, "method": "initialize", "params": _INITIALIZE},
        {"method": "notifications/initialized"},
        *({"id": request_id, "method": "tools/list"} for request_id in ids),
    ]
    result = _run(_env(SIE_API_KEY=_KEY), stdin="".join(json.dumps({"jsonrpc": "2.0", **m}) + "\n" for m in messages))

    assert sorted(json.loads(line)["id"] for line in result.stdout.splitlines()) == [1, *ids]
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("variables", "expected"),
    [
        ({}, "SIE_API_KEY is not set"),
        ({"SIE_API_KEY": " "}, "SIE_API_KEY is not set"),
        ({"SIE_BASE_URL": ""}, "SIE_API_KEY is not set"),
        ({"SIE_BASE_URL": "https://API.superlinked.com/"}, "SIE_API_KEY is not set"),
        ({"SIE_BASE_URL": "", "SIE_API_KEY": _KEY}, "SIE_BASE_URL is set but blank"),
        ({"SIE_BASE_URL": f"{_HOST}:8080", "SIE_API_KEY": _KEY}, "SIE_BASE_URL must be an absolute"),
        ({"SIE_BASE_URL": f"https://user:pw@{_HOST}", "SIE_API_KEY": _KEY}, "SIE_BASE_URL must not carry credentials"),
        ({"SIE_BASE_URL": f"https://<{_HOST}>", "SIE_API_KEY": _KEY}, "SIE_BASE_URL must name a host"),
        ({"SIE_BASE_URL": f"https://my {_HOST}", "SIE_API_KEY": _KEY}, "SIE_BASE_URL must name a host"),
        ({"SIE_BASE_URL": f"https://user:pw@my {_HOST}"}, "SIE_BASE_URL must name a host"),
        ({"SIE_API_KEY": f"\u201c{_KEY}\u201d"}, "SIE_API_KEY must be ASCII"),
        ({"SIE_API_KEY": f"{_KEY}\x01"}, "SIE_API_KEY contains a control character"),
    ],
)
def test_unusable_settings_end_with_one_line_on_stderr(variables: dict[str, str], expected: str) -> None:
    result = _run(_env(**variables))

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.startswith(f"sie-mcp: {expected}")
    assert result.stderr.count("\n") == 1
    assert _KEY not in result.stderr
    assert _HOST not in result.stderr


def test_a_url_with_a_user_and_password_needs_no_key() -> None:
    result = _run(_env(SIE_BASE_URL=f"https://user:pw@{_HOST}"))

    assert result.returncode == 0, result.stderr


def test_env_file_of_the_project_is_not_read(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("FASTMCP_PORT=8000\n", encoding="utf-16")

    result = _run(_env(SIE_API_KEY=_KEY), cwd=tmp_path)

    assert result.returncode == 0, result.stderr


def test_a_setting_of_the_http_edge_has_no_effect() -> None:
    result = _run(_env(SIE_API_KEY=_KEY, SIE_MCP_PUBLIC_URL="https://mcp.example.com/mcp"))

    assert result.returncode == 0, result.stderr


def test_tracebacks_stay_short() -> None:
    result = _run(_env(SIE_API_KEY=_KEY), program=("-c", _MAIN_THAT_FAILS))

    assert "Traceback" in result.stderr
    assert "locals" not in result.stderr
    assert _KEY not in result.stderr


def test_logs_can_be_json_and_stay_off_stdout() -> None:
    result = _run(_env(SIE_API_KEY=_KEY), "--log-level", "debug", "--json-logs")

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert {"timestamp", "level", "logger", "message"} <= json.loads(result.stderr.splitlines()[0]).keys()


class _Session:
    """The client end of ``serve`` on streams without a buffer, so that each step can be awaited."""

    def __init__(self, server: Server[Any, Any], tasks: TaskGroup) -> None:
        self._to_server, incoming = anyio.create_memory_object_stream[SessionMessage | Exception]()
        outgoing, self.answers = anyio.create_memory_object_stream[SessionMessage]()
        self._ended = anyio.Event()

        async def run() -> None:
            await serve(server, incoming, outgoing)
            self._ended.set()

        tasks.start_soon(run)

    async def send(self, **message: Any) -> None:
        await self._to_server.send(SessionMessage(JSONRPCMessage.model_validate({"jsonrpc": "2.0", **message})))

    async def receive(self) -> Any:
        return (await self.answers.receive()).message.root

    async def initialize(self) -> None:
        await self.send(id="initialize", method="initialize", params=_INITIALIZE)
        assert (await self.receive()).id == "initialize"
        await self.send(method="notifications/initialized")

    async def start_call(self, request_id: int = 2) -> None:
        await self.initialize()
        await self.send(id=request_id, method="tools/call", params=_CALL)

    async def wait_for_blocked_answer(self) -> None:
        while not self.answers.statistics().tasks_waiting_send:  # noqa: ASYNC110 - the stream has no event for it
            await anyio.sleep(0.01)

    async def leave(self) -> None:
        await self._to_server.aclose()

    async def wait_for_end(self) -> None:
        """Wait until ``serve`` returns. It does not while an answer still waits to be received."""
        await self._ended.wait()

    async def cancel_call(self) -> None:
        await self.send(method="notifications/cancelled", params={"requestId": 2})
        # Until the server has handled it. Sending it only hands it over.
        await anyio.wait_all_tasks_blocked()

    async def assert_still_serves(self) -> None:
        await self.send(id=3, method="tools/call", params=_CALL)
        answer = await self.receive()
        assert answer.id == 3
        assert "Paid in full." in str(answer.result)


@asynccontextmanager
async def _session() -> AsyncIterator[_Session]:
    server = build_server(MCPConfig.from_env())._mcp_server
    with anyio.fail_after(_TIMEOUT_S):
        async with anyio.create_task_group() as tasks:
            yield _Session(server, tasks)
            tasks.cancel_scope.cancel()


async def test_cancel_ends_a_running_call(fake_sie: _FakeSIE, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_BASE_URL", fake_sie.url)
    fake_sie.answer.clear()
    async with _session() as session:
        await session.start_call()
        assert await anyio.to_thread.run_sync(fake_sie.received.wait, _TIMEOUT_S)

        await session.cancel_call()

        assert (await session.receive()).error.message == "Request cancelled"
        fake_sie.answer.set()
        await session.assert_still_serves()


async def test_a_cancel_right_after_its_call_ends_the_call(fake_sie: _FakeSIE, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_BASE_URL", fake_sie.url)
    async with _session() as session:
        await session.start_call()

        await session.cancel_call()

        assert (await session.receive()).error.message == "Request cancelled"
        assert not fake_sie.received.is_set()
        await session.assert_still_serves()


async def test_cancel_during_the_answer_leaves_the_server_running(
    fake_sie: _FakeSIE, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIE_BASE_URL", fake_sie.url)
    async with _session() as session:
        await session.start_call()
        await session.wait_for_blocked_answer()

        await session.cancel_call()

        assert "Paid in full." in str((await session.receive()).result)
        await session.assert_still_serves()


@pytest.mark.parametrize("last_method", ["tools/list", "no/such/method"])
async def test_requests_sent_just_before_the_client_leaves_are_answered(
    monkeypatch: pytest.MonkeyPatch, last_method: str
) -> None:
    monkeypatch.setenv("SIE_API_KEY", _KEY)
    async with _session() as session:
        await session.initialize()
        await session.send(id=2, method="tools/list")
        await session.send(id=3, method=last_method)

        await session.leave()

        assert {(await session.receive()).id for _ in range(2)} == {2, 3}
        await session.wait_for_end()


async def test_two_requests_with_one_id_do_not_stop_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_API_KEY", _KEY)
    async with _session() as session:
        await session.initialize()
        await session.send(id=2, method="tools/list")
        await session.send(id=2, method="tools/list")

        assert [(await session.receive()).id for _ in range(2)] == [2, 2]
        await session.leave()
        await session.wait_for_end()


async def test_the_server_ends_when_nobody_receives_its_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_API_KEY", _KEY)
    async with _session() as session:
        await session.initialize()
        await session.send(id=2, method="tools/list")

        session.answers.close()
        await session.leave()

        await session.wait_for_end()


async def test_the_answer_of_a_finished_call_is_sent_when_the_client_leaves(
    fake_sie: _FakeSIE, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIE_BASE_URL", fake_sie.url)
    async with _session() as session:
        await session.start_call()
        await session.wait_for_blocked_answer()

        await session.leave()
        await anyio.wait_all_tasks_blocked()

        assert "Paid in full." in str((await session.receive()).result)
        await session.wait_for_end()


@pytest.mark.parametrize("params", [None, {}, {"requestId": None}, {"requestId": [2]}, {"requestId": {"id": 2}}])
async def test_a_cancel_that_names_no_request_is_dropped(
    fake_sie: _FakeSIE, monkeypatch: pytest.MonkeyPatch, params: dict[str, Any] | None
) -> None:
    monkeypatch.setenv("SIE_BASE_URL", fake_sie.url)
    async with _session() as session:
        await session.start_call()

        await session.send(method="notifications/cancelled", params=params)

        assert "Paid in full." in str((await session.receive()).result)
        await session.assert_still_serves()


@pytest.mark.parametrize(("request_id", "equal"), [(1, True), (0, False)])
async def test_a_boolean_cancels_no_call(
    fake_sie: _FakeSIE, monkeypatch: pytest.MonkeyPatch, request_id: int, equal: bool
) -> None:
    monkeypatch.setenv("SIE_BASE_URL", fake_sie.url)
    fake_sie.answer.clear()
    async with _session() as session:
        await session.start_call(request_id)
        assert await anyio.to_thread.run_sync(fake_sie.received.wait, _TIMEOUT_S)

        await session.send(method="notifications/cancelled", params={"requestId": equal})
        await anyio.wait_all_tasks_blocked()

        fake_sie.answer.set()
        assert "Paid in full." in str((await session.receive()).result)
        await session.assert_still_serves()
