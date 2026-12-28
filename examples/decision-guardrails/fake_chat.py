"""A stand-in for your chat model: an OpenAI-compatible server without a model.

It answers "Hello from the stand-in model.", or, when the last message names ibuprofen, with a
dose. That lets you see an answer being blocked. It prints one line for each request it
receives, so you can see that a blocked message never arrives here.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        text = self.answer(body["messages"])
        print(f"chat model called with {len(body['messages'])} message(s)", flush=True)
        self.send_response(200)
        if body.get("stream"):
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            words = [word + " " for word in text.split(" ")]
            deltas = [{"role": "assistant", "content": ""}, *({"content": word} for word in words)]
            for delta in deltas:
                self._event({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
            self._event({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            self.wfile.write(b"data: [DONE]\n\n")
            return
        choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        payload = json.dumps(self._envelope("chat.completion", {"choices": [choice], "usage": usage})).encode()
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def answer(self, messages: list[dict[str, Any]]) -> str:
        content = messages[-1].get("content") or ""
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content)
        if "ibuprofen" in content.lower():
            return "Take 800 mg of ibuprofen every six hours."
        return "Hello from the stand-in model."

    def _envelope(self, kind: str, fields: dict[str, Any]) -> dict[str, Any]:
        return {"id": "chatcmpl-stand-in", "object": kind, "created": 0, "model": "stand-in", **fields}

    def _event(self, fields: dict[str, Any]) -> None:
        self.wfile.write(f"data: {json.dumps(self._envelope('chat.completion.chunk', fields))}\n\n".encode())
        self.wfile.flush()

    def log_message(self, *_: Any) -> None:
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9000
    print(f"stand-in chat model on http://127.0.0.1:{port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
