"""MCP over stdin and stdout, for a coding agent that starts ``sie-mcp`` as its child process."""

import os
from pathlib import Path
from typing import Any, Self, cast

import anyio
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import McpError
from mcp.shared.message import SessionMessage
from mcp.types import CallToolRequest, ErrorData, JSONRPCNotification, JSONRPCRequest, RequestId, ServerResult

from sie_mcp.config import MCPConfig
from sie_mcp.server import build_server


def run_stdio(config: MCPConfig) -> None:
    """Serve one client over stdin and stdout until it closes stdin."""
    # FastMCP reads .env from the working directory, which here is the user's project.
    # No tool opens a file by its path, so the process can work from its own directory.
    os.chdir(Path(__file__).parent)
    anyio.run(_run, build_server(config)._mcp_server)


class _MessagesWithoutCancels:
    """The client's messages for the MCP session, without its cancel notifications.

    The session stops for good when a cancel reaches it while the answer to the same request
    is on its way out. So it never sees one: a cancel ends its tool call here, and one for any
    other request is dropped. Each call gets its scope before the session sees it, because the
    session reads on, perhaps a cancel, before the call runs. The session reads directly from
    ``incoming``, because a stream in between would tell it that the client left before it has
    answered the last request.
    """

    def __init__(
        self, incoming: MemoryObjectReceiveStream[SessionMessage | Exception], calls: dict[RequestId, anyio.CancelScope]
    ) -> None:
        self._incoming = incoming
        self._calls = calls

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self._incoming.aclose()

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> SessionMessage | Exception:
        while True:
            message = await anext(self._incoming)
            content = message.message.root if isinstance(message, SessionMessage) else None
            if isinstance(content, JSONRPCRequest) and content.method == "tools/call":
                self._calls[content.id] = anyio.CancelScope()
            if not isinstance(content, JSONRPCNotification) or content.method != "notifications/cancelled":
                return message
            request_id = (content.params or {}).get("requestId")
            # The client can send any JSON value here: one that cannot be a key, or ``true``, which equals 1.
            if isinstance(request_id, str | int) and not isinstance(request_id, bool) and request_id in self._calls:
                self._calls[request_id].cancel()


async def _run(server: Server[Any, Any]) -> None:
    async with stdio_server() as (incoming, outgoing):
        await serve(server, incoming, outgoing)


async def serve(
    server: Server[Any, Any],
    incoming: MemoryObjectReceiveStream[SessionMessage | Exception],
    outgoing: MemoryObjectSendStream[SessionMessage],
) -> None:
    """Run ``server`` on one client's messages until the client leaves."""
    calls: dict[RequestId, anyio.CancelScope] = {}
    handle_call = server.request_handlers[CallToolRequest]

    async def handle_cancellable_call(request: CallToolRequest) -> ServerResult:
        request_id = server.request_context.request_id
        with calls[request_id]:
            try:
                return await handle_call(request)
            finally:
                calls.pop(request_id, None)
        raise McpError(ErrorData(code=0, message="Request cancelled"))

    server.request_handlers[CallToolRequest] = handle_cancellable_call
    # The session only iterates over the stream and closes it.
    messages = cast("MemoryObjectReceiveStream[SessionMessage | Exception]", _MessagesWithoutCancels(incoming, calls))
    await server.run(messages, outgoing, server.create_initialization_options())
