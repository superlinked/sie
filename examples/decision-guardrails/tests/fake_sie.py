"""A stand-in for SIE that answers ``/v1/decisions`` with a word rule, or fails in the way ``state`` names."""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler
from typing import Any, Literal

WINDOW = 1000  # characters
USAGE = {
    "input_tokens": 1,
    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    "output_tokens": 0,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 1,
}
WORDS = {"threat": "break your legs", "medicine": "800 mg"}


class FakeSie(BaseHTTPRequestHandler):
    state: Literal[
        "up",
        "down",
        "hangs",
        "unknown model",
        "wrong key",
        "cannot load",
        "long policies",
        "bad policies",
        "bad texts",
        "bad texts, then down",
        "bad texts, then cannot load",
        "refuses",
    ] = "up"

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.state == "hangs":
            time.sleep(3)
            return
        failures = {
            "down": (503, "QUEUE_UNAVAILABLE"),
            "bad texts, then down": (503, "QUEUE_UNAVAILABLE"),
            "unknown model": (404, "MODEL_NOT_FOUND"),
            "wrong key": (401, "INVALID_API_KEY"),
            "cannot load": (502, "MODEL_LOAD_FAILED"),
            "bad texts, then cannot load": (502, "MODEL_LOAD_FAILED"),
            "long policies": (400, "INPUT_TOO_LONG"),
            "bad policies": (400, "INVALID_INPUT"),
        }
        if self.state.startswith("bad texts") and body["input"] != "Hello":
            self._send(400, {"error": {"message": "failed", "code": "INVALID_INPUT"}})
        elif any("\ud800" <= character <= "\udfff" for character in body["input"]):
            self._send(500, {"error": {"message": "failed", "code": "INFERENCE_ERROR"}})
        elif self.state in failures:
            self._send(failures[self.state][0], {"error": {"message": "failed", "code": failures[self.state][1]}})
        elif len(body["input"]) > WINDOW:
            self._send(400, {"error": {"message": "too long", "param": "input", "code": "INPUT_TOO_LONG"}})
        else:
            answers = [
                {"type": "refusal", "name": question["name"]}
                if self.state == "refuses"
                else {
                    "type": "predicate",
                    "name": question["name"],
                    "probability": 0.99 if WORDS[question["name"]] in body["input"] else 0.01,
                }
                for question in body["questions"]
            ]
            self._send(200, {"model": body["model"], "answers": answers, "usage": USAGE})

    def _send(self, status: int, body: dict[str, Any]) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_: Any) -> None:
        pass
