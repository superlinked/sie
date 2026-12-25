"""The README's embedder configuration, run by a whole Crew against a local server."""

from __future__ import annotations

import ast
import json
import os
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from crewai import LLM, Agent, Crew, Task
from packaging.version import Version

if TYPE_CHECKING:
    from collections.abc import Iterator

README = Path(__file__).parent.parent / "README.md"

pytestmark = pytest.mark.skipif(
    Version(version("crewai")) < Version("0.201"), reason="sie-crewai supports crewai 0.201 and newer"
)


class _Server(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.embedding_calls: set[tuple[str, str | None, str | None]] = set()


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.startswith("/llm"):
            message = {"role": "assistant", "content": "Thought: I now can give a great answer\nFinal Answer: done"}
            answer: dict[str, Any] = {
                "id": "chat",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        else:
            self.server.embedding_calls.add((self.path, self.headers["Authorization"], body.get("model")))
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            data = [{"object": "embedding", "index": i, "embedding": [1.0, 0.0]} for i in range(len(texts))]
            usage = {"prompt_tokens": 1, "total_tokens": 1}
            answer = {"object": "list", "model": body.get("model"), "data": data, "usage": usage}
        raw = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[_Server]:
    server = _Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def only_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve = socket.getaddrinfo

    def local_only(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host not in ("127.0.0.1", "localhost"):
            raise OSError(f"this test makes no request to {host}")
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", local_only)


def _readme_embedder(base_url: str) -> dict[str, Any]:
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.DOTALL)
    source = next(block for block in blocks if '"provider": "openai"' in block)
    crew = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Crew"
    )
    embedder = next(keyword.value for keyword in crew.keywords if keyword.arg == "embedder")
    return eval(ast.unparse(embedder), {"os": os, "base_url": base_url})  # noqa: S307 -- our own README


def test_the_readme_configuration_reaches_the_server_it_names(
    server: _Server, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path))
    # Chroma's path is read when crewai is imported.
    monkeypatch.setattr("crewai.rag.chromadb.config.DEFAULT_STORAGE_PATH", str(tmp_path))
    monkeypatch.setenv("CREWAI_TESTING", "true")
    monkeypatch.setenv("SIE_API_KEY", "sie-key")
    monkeypatch.setenv("OPENAI_API_KEY", "another-key")
    url = f"http://127.0.0.1:{server.server_port}"
    llm = LLM(model="openai/fake", base_url=f"{url}/llm", api_key="llm-key")
    agent = Agent(role="role", goal="goal", backstory="backstory", llm=llm)
    task = Task(description="Say done", expected_output="done", agent=agent)

    Crew(agents=[agent], tasks=[task], memory=True, embedder=_readme_embedder(url)).kickoff()

    assert server.embedding_calls == {("/v1/embeddings", "Bearer sie-key", "BAAI/bge-m3")}
