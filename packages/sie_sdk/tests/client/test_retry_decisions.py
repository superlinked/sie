"""Retry decisions shared by both clients are plain functions of their inputs."""

from __future__ import annotations

import ast
import inspect
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest
from sie_sdk.client import _retry
from sie_sdk.client._retry import next_oom_retry_delay
from sie_sdk.client.errors import ResourceExhaustedError

NOW = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)


def _resource_exhausted(retry_after: str | None = None) -> httpx.Response:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    body = {"detail": {"code": "RESOURCE_EXHAUSTED", "message": "Out of memory"}}
    return httpx.Response(503, json=body, headers=headers)


def test_oom_decision_returns_the_server_hint_inside_the_budget() -> None:
    delay = next_oom_retry_delay(
        _resource_exhausted("3"), elapsed=10.0, oom_retries=0, max_oom_retries=3, timeout=60.0, model="m", now=NOW
    )
    assert delay == 3.0


@pytest.mark.parametrize(
    ("elapsed", "oom_retries", "retry_after"),
    [(0.0, 3, "1"), (60.0, 0, "1"), (58.0, 0, "5")],
    ids=["retries_spent", "budget_spent", "wait_would_end_budget"],
)
def test_oom_decision_raises_when_no_retry_fits(elapsed: float, oom_retries: int, retry_after: str) -> None:
    with pytest.raises(ResourceExhaustedError) as excinfo:
        next_oom_retry_delay(
            _resource_exhausted(retry_after),
            elapsed=elapsed,
            oom_retries=oom_retries,
            max_oom_retries=3,
            timeout=60.0,
            model="m",
            now=NOW,
        )
    assert excinfo.value.retries == oom_retries


def test_retry_module_never_sleeps_or_reads_a_clock() -> None:
    tree = ast.parse(inspect.getsource(_retry))
    imported = {
        alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    }
    imported |= {
        node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert imported.isdisjoint({"time", "asyncio", "httpx", "aiohttp", "socket"})


def test_an_http_date_retry_after_is_measured_against_the_given_now() -> None:
    response = _resource_exhausted(format_datetime(NOW + timedelta(seconds=7), usegmt=True))
    decide = {"elapsed": 0.0, "max_oom_retries": 3, "timeout": 60.0, "model": "m", "now": NOW}
    assert next_oom_retry_delay(response, oom_retries=0, **decide) == 7.0
    assert next_oom_retry_delay(response, oom_retries=0, **decide) == 7.0
    later = {**decide, "now": NOW + timedelta(seconds=5)}
    assert next_oom_retry_delay(response, oom_retries=0, **later) == 2.0
    with pytest.raises(ResourceExhaustedError) as excinfo:
        next_oom_retry_delay(response, oom_retries=3, **decide)
    assert excinfo.value.retry_after == 7.0


def test_retry_module_never_reads_the_wall_clock() -> None:
    tree = ast.parse(inspect.getsource(_retry))
    called = {
        node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert called.isdisjoint({"now", "utcnow", "today", "time", "monotonic"})


def test_a_control_character_in_the_model_name_does_not_reach_the_message() -> None:
    with pytest.raises(ResourceExhaustedError, match=r"for model 'mforged'$"):
        next_oom_retry_delay(
            _resource_exhausted("1"),
            elapsed=0.0,
            oom_retries=3,
            max_oom_retries=3,
            timeout=60.0,
            model="m\r\nforged",
            now=NOW,
        )
