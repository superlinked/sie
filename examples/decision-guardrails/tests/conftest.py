"""The tests run the real host libraries against stand-ins for the chat model and for SIE.

Set ``SIE_BASE_URL`` to run them against your own SIE server. The tests that break SIE are then skipped.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, ClassVar

import pytest
from fake_sie import FakeSie

import fake_chat
from policy_check import POLICIES, PolicyCheck

REAL_SIE = "SIE_BASE_URL" in os.environ


def serve(handler: type[BaseHTTPRequestHandler]) -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


class Chat(fake_chat.Handler):
    requests: ClassVar[list[list[dict[str, Any]]]] = []

    def answer(self, messages: list[dict[str, Any]]) -> str:
        Chat.requests.append(messages)
        return super().answer(messages)


def pytest_configure() -> None:
    os.environ.setdefault("SIE_BASE_URL", serve(FakeSie))
    os.environ["CHAT_BASE_URL"] = f"{serve(Chat)}/v1"


@pytest.fixture(autouse=True)
def chat_requests() -> list[list[dict[str, Any]]]:
    """The messages of every request that reached the chat model."""
    Chat.requests.clear()
    return Chat.requests


@pytest.fixture
def break_sie() -> Iterator[Callable[[Any], None]]:
    if REAL_SIE:
        pytest.skip("needs the stand-in for SIE")
    yield lambda state: setattr(FakeSie, "state", state)
    FakeSie.state = "up"


@pytest.fixture
def policy_check_with(tmp_path: Path) -> Callable[..., PolicyCheck]:
    def build(**changes: Any) -> PolicyCheck:
        path = tmp_path / "policies.json"
        path.write_text(json.dumps(json.loads(POLICIES.read_text()) | changes))
        return PolicyCheck(path)

    return build
