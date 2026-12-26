"""Server-Sent Events parsing for the SIE SDK streaming surfaces.

The parsers consume an iterator of already-decoded text *lines* (newline
stripped) so they work for both transports the SDK uses: the sync client
feeds :func:`iter_text_lines` over httpx's bytes; the async client feeds an
adapter over aiohttp's byte ``StreamReader``. The only job here is to pull the ``data:``
payload out of each line and honour the ``[DONE]`` terminator.

Scope mirrors the gateway (``packages/sie_gateway/src/handlers/sse.rs``):
the SIE gateway emits one single-line ``data: <json>`` event per chunk plus
the literal ``data: [DONE]`` terminator. Blank separator lines and ``:``
keep-alive comments are skipped. Responses events also carry an ``event:``
line, which is skipped because the payload repeats it as ``type``; ``id:`` /
``retry:`` fields and multi-line ``data:`` continuations are not produced
and are not handled here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .errors import SIEConnectionError

if TYPE_CHECKING:
    from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator

_SSE_DONE = "[DONE]"
SSE_MAX_LINE_BYTES = 8 * 1024 * 1024
_RESPONSES_TERMINAL_EVENTS = frozenset({"response.completed", "response.incomplete"})


class SSECompletion:
    """Distinguish transport EOF from a completed generation.

    A gateway ``[DONE]`` marker ends every surface. Without that marker,
    native generation must have emitted ``done: true``; chat must have
    finished every requested choice; Responses must have emitted
    ``response.completed`` or ``response.incomplete``. Usage-only chat events
    do not complete a stream and do not erase an earlier finish event.
    """

    def __init__(self, *, chat_choices: int | None = None, responses: bool = False) -> None:
        self.done = False
        self._native_terminal = False
        self._responses = responses
        self._chat_choices = chat_choices
        if chat_choices is not None and (type(chat_choices) is not int or chat_choices <= 0):
            # The gateway still validates the unchanged request. A malformed
            # option must not make an empty successful body look complete.
            self._chat_choices = 1
        self._finished_choices: set[int] = set()

    def observe(self, chunk: Any) -> None:
        if not isinstance(chunk, dict):
            return
        if self._responses:
            if chunk.get("type") in _RESPONSES_TERMINAL_EVENTS:
                self._native_terminal = True
            return
        if self._chat_choices is None:
            if chunk.get("done") is True:
                self._native_terminal = True
            return
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            return
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            index = choice.get("index")
            finish = choice.get("finish_reason")
            if type(index) is int and 0 <= index < self._chat_choices and isinstance(finish, str) and finish:
                self._finished_choices.add(index)

    def require_complete(self) -> None:
        if self.done or self._native_terminal:
            return
        if self._chat_choices is not None and len(self._finished_choices) == self._chat_choices:
            return
        msg = "Connection lost during stream: response ended before generation completed"
        raise SIEConnectionError(msg)


def iter_text_lines(chunks: Iterable[bytes]) -> Iterator[str]:
    """Decode a streamed body into lines that end only at CR, LF or CRLF.

    httpx's ``iter_lines`` splits like ``str.splitlines``, which also ends a
    line at characters a JSON string may hold raw, such as U+2028. A CRLF cut
    in two by the transport gives an extra empty line, which the parser skips.
    """
    line: list[bytes] = []
    for chunk in chunks:
        for piece in chunk.splitlines(keepends=True):
            line.append(piece)
            if piece.endswith((b"\n", b"\r")):
                yield decode_line(b"".join(line))
                line.clear()
    if line:
        yield decode_line(b"".join(line))


def decode_line(line: bytes) -> str:
    """The text of one line without its line end."""
    return line.decode("utf-8", errors="replace").rstrip("\r\n")


def _extract_data_payload(line: str) -> str | None:
    """Return the ``data:`` payload of one SSE line, or ``None`` to skip.

    Blank lines (event separators), ``:`` keep-alive comments and a
    ``data:`` line without a value yield ``None``. A byte order mark, which
    may open the stream, is dropped. Per the SSE spec a single leading space
    after the colon is stripped.
    """
    line = line.removeprefix("\ufeff")
    if not line or line.startswith(":"):
        return None
    if not line.startswith("data:"):
        return None
    value = line[len("data:") :]
    return value.removeprefix(" ") or None


def iter_sse_payloads(lines: Iterable[str], *, completion: SSECompletion | None = None) -> Iterator[str]:
    """Yield ``data:`` payloads from an iterable of SSE lines.

    Stops (without yielding) on the ``[DONE]`` sentinel or a clean EOF.
    When supplied, ``completion`` records the sentinel so the caller can
    validate natural EOF after inspecting the semantic terminal chunks.
    The caller owns the underlying stream; closing it cancels the upstream
    request (the gateway forwards the disconnect so the worker stops
    generating).
    """
    for line in lines:
        payload = _extract_data_payload(line)
        if payload is None:
            continue
        if payload == _SSE_DONE:
            if completion is not None:
                completion.done = True
            return
        yield payload


async def aiter_sse_payloads(
    lines: AsyncIterable[str], *, completion: SSECompletion | None = None
) -> AsyncIterator[str]:
    """Async counterpart to :func:`iter_sse_payloads`."""
    async for line in lines:
        payload = _extract_data_payload(line)
        if payload is None:
            continue
        if payload == _SSE_DONE:
            if completion is not None:
                completion.done = True
            return
        yield payload
