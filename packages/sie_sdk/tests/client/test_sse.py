"""Tests for the SSE payload iterators (``sie_sdk.client._sse``)."""

from __future__ import annotations

import pytest
from sie_sdk.client._sse import aiter_sse_payloads, iter_sse_payloads, iter_text_lines


async def _alines(lines: list[str]):
    for line in lines:
        yield line


def _lines() -> list[str]:
    return [
        'data: {"a":1}',
        "",  # event separator (blank line)
        ": keep-alive comment",  # comment → skipped
        'data: {"b":2}',
        "data: [DONE]",
        'data: {"never":true}',  # after [DONE] → must not be yielded
    ]


def test_iter_sse_payloads_extracts_data_and_stops_on_done() -> None:
    out = list(iter_sse_payloads(_lines()))
    assert out == ['{"a":1}', '{"b":2}']


def test_iter_sse_payloads_strips_single_leading_space() -> None:
    # "data:" prefix removed, then exactly one leading space stripped.
    assert list(iter_sse_payloads(["data:  x", "data:y"])) == [" x", "y"]


def test_iter_sse_payloads_skips_blank_and_comment_lines() -> None:
    assert list(iter_sse_payloads(["", ": ka", "data: only"])) == ["only"]


def test_iter_sse_payloads_skips_empty_data_and_a_byte_order_mark() -> None:
    assert list(iter_sse_payloads(["\ufeffdata: x", "data:", "data: ", "data: y"])) == ["x", "y"]


@pytest.mark.parametrize("size", [1, 2, 3, 100])
def test_iter_text_lines_joins_lines_cut_by_the_transport(size: int) -> None:
    body = "one\u2028\x0b\x0c\x1c\u0085\r\ntwo\rthree\nfour".encode()
    lines = iter_text_lines(body[start : start + size] for start in range(0, len(body), size))
    assert [line for line in lines if line] == ["one\u2028\x0b\x0c\x1c\u0085", "two", "three", "four"]


@pytest.mark.asyncio
async def test_aiter_sse_payloads_extracts_data_and_stops_on_done() -> None:
    out = [p async for p in aiter_sse_payloads(_alines(_lines()))]
    assert out == ['{"a":1}', '{"b":2}']
