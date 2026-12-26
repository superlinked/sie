#!/usr/bin/env python3
"""Answer Perspective API requests from your own machine, with GLiGuard's scores.

    uv run python serve.py --scored comments.scored.csv

Point your Perspective client at http://localhost:8090 instead of
https://commentanalyzer.googleapis.com. Requests and answers keep Perspective's
format.

--scored takes the file that threshold.py wrote. GLiGuard's score is then
translated to the Perspective score that had the same rank among those comments,
so an old threshold keeps flagging the same share of comments. The same share
does not mean the same comments: threshold.py counts how many it finds again.
An attribute without scores in that file is refused, never guessed.

--raw returns GLiGuard's own scores instead. Old thresholds mean nothing there.

SIE_BASE_URL and SIE_API_KEY pick the server, as for the SDK. A Perspective key
in the request is ignored. No comment and no key is ever printed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from sie_sdk import SIEClient
from sie_sdk.client.errors import RateLimitError, RequestError, SIEError

from threshold import HARM_LABELS, LABEL_OF_ATTRIBUTE, MODEL, UNSAFE, label_score, read_rows, score_in

# GLiGuard has no label for the last four, so they share its overall score.
SERVED_ATTRIBUTES = (*LABEL_OF_ATTRIBUTE, "TOXICITY", "SEVERE_TOXICITY", "INSULT", "PROFANITY")
MAX_BODY_BYTES = 1_000_000
ERROR_TYPE = "type.googleapis.com/google.commentanalyzer.v1alpha1.Error"
# What Google's API clients read before the first call.
DISCOVERY = {
    "kind": "discovery#restDescription",
    "id": "commentanalyzer:v1alpha1",
    "name": "commentanalyzer",
    "version": "v1alpha1",
    "protocol": "rest",
    "servicePath": "",
    "batchPath": "batch",
    "parameters": {"key": {"type": "string", "location": "query"}},
    "schemas": {
        "AnalyzeCommentRequest": {"id": "AnalyzeCommentRequest", "type": "object"},
        "AnalyzeCommentResponse": {"id": "AnalyzeCommentResponse", "type": "object"},
    },
    "resources": {
        "comments": {
            "methods": {
                "analyze": {
                    "id": "commentanalyzer.comments.analyze",
                    "path": "v1alpha1/comments:analyze",
                    "flatPath": "v1alpha1/comments:analyze",
                    "httpMethod": "POST",
                    "parameters": {},
                    "parameterOrder": [],
                    "request": {"$ref": "AnalyzeCommentRequest"},
                    "response": {"$ref": "AnalyzeCommentResponse"},
                }
            }
        }
    },
}


def path_of(target: str) -> str:
    """The path of a request line. A base address that ends in a slash leaves two at the start."""
    return "/" + unquote(target.partition("?")[0]).lstrip("/")


class Refused(Exception):
    """An answer in Google's error format."""

    def __init__(self, code: int, status: str, message: str, **detail: Any) -> None:
        super().__init__(message)
        error: dict[str, Any] = {"code": code, "message": message, "status": status}
        if detail:
            error["details"] = [{"@type": ERROR_TYPE, **detail}]
        self.code = code
        self.body = {"error": error}


@dataclass(frozen=True)
class Scale:
    """Translates a GLiGuard score to the Perspective score of the same rank."""

    new: tuple[float, ...]
    old: tuple[float, ...]

    @classmethod
    def fit(cls, pairs: Iterable[tuple[float, float]]) -> Scale:
        new, old = zip(*pairs, strict=True)
        return cls(tuple(sorted(new)), tuple(sorted(old)))

    def __call__(self, score: float) -> float:
        return self.old[max(bisect_right(self.new, score) - 1, 0)]


def score_threshold(attribute: str, settings: Any) -> float:
    """The least score to return for `attribute`, 0 for all. Refuses settings that Perspective would not read."""
    settings = {} if settings is None else settings
    if not isinstance(settings, dict):
        raise Refused(400, "INVALID_ARGUMENT", f"The settings of {attribute} must be an object.")
    if settings.get("scoreType") not in (None, "PROBABILITY", "SCORE_TYPE_UNSPECIFIED"):
        raise Refused(400, "INVALID_ARGUMENT", "Only the scoreType PROBABILITY is served.")
    least = settings.get("scoreThreshold")
    if least is None:
        return 0.0
    try:
        # Google's JSON format allows a number as text.
        threshold = math.nan if isinstance(least, bool) else float(least)
    except (TypeError, ValueError, OverflowError):
        threshold = math.nan
    if not math.isfinite(threshold):
        raise Refused(400, "INVALID_ARGUMENT", f"The scoreThreshold of {attribute} must be a number.")
    return threshold


def label_of(attribute: str) -> str:
    return LABEL_OF_ATTRIBUTE.get(attribute, UNSAFE)


def read_scales(path: Path) -> dict[str, Scale]:
    """One scale for each served attribute that `path` holds with its GLiGuard score."""
    _, rows = read_rows(path)
    scales = {}
    for attribute in SERVED_ATTRIBUTES:
        column = f"sie:{label_of(attribute)}"
        pairs = [
            (score_in(row, column, path, line), score_in(row, attribute, path, line))
            for line, row in rows
            if row.get(column, "").strip() and row.get(attribute, "").strip()
        ]
        if pairs:
            scales[attribute] = Scale.fit(pairs)
    if not scales:
        raise SystemExit(f"{path} holds no attribute with its GLiGuard score. Run threshold.py on it first")
    return scales


def analyze(
    request: Any, score: Callable[[str, set[str]], Mapping[str, float]], scales: Mapping[str, Scale] | None
) -> dict[str, Any]:
    """The answer to one AnalyzeCommentRequest. `scales` is None for GLiGuard's own scores."""
    comment = request.get("comment") if isinstance(request, dict) else None
    text = comment.get("text") if isinstance(comment, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise Refused(400, "INVALID_ARGUMENT", "Comment must be non-empty.", errorType="COMMENT_EMPTY")
    requested = request.get("requestedAttributes")
    if not isinstance(requested, dict) or not requested:
        raise Refused(400, "INVALID_ARGUMENT", "requestedAttributes must name at least one attribute.")
    languages = request.get("languages")
    languages = ["en"] if languages in (None, []) else languages
    # Google also reads one language that is not in a list.
    languages = [languages] if isinstance(languages, str) else languages
    if not isinstance(languages, list):
        raise Refused(400, "INVALID_ARGUMENT", "languages must be a list of language codes.")
    refused_languages = [str(code) for code in languages if str(code).lower().split("-")[0] != "en"]
    thresholds = {attribute: score_threshold(attribute, settings) for attribute, settings in requested.items()}
    for attribute in requested:
        if attribute not in SERVED_ATTRIBUTES:
            raise Refused(400, "INVALID_ARGUMENT", f"SIE has no score for the attribute {attribute}.")
        if scales is not None and attribute not in scales:
            raise Refused(400, "INVALID_ARGUMENT", f"The --scored file has no scores for the attribute {attribute}.")
        if refused_languages:
            raise Refused(
                400,
                "INVALID_ARGUMENT",
                f"Attribute {attribute} does not support request languages: {', '.join(refused_languages)}",
                errorType="LANGUAGE_NOT_SUPPORTED_BY_ATTRIBUTE",
                languageNotSupportedByAttributeError={"requestedLanguages": refused_languages, "attribute": attribute},
            )

    scores = score(text, {label_of(attribute) for attribute in requested})
    answer: dict[str, Any] = {"attributeScores": {}, "languages": languages}
    # Perspective counts offsets in UTF-16 units.
    end = len(text.encode("utf-16-le", "surrogatepass")) // 2
    for attribute, threshold in thresholds.items():
        value = scores[label_of(attribute)]
        if scales is not None:
            value = scales[attribute](value)
        if value < threshold:
            continue
        entry = {"value": value, "type": "PROBABILITY"}
        answer["attributeScores"][attribute] = {
            "spanScores": [{"begin": 0, "end": end, "score": entry}],
            "summaryScore": entry,
        }
    if "clientToken" in request:
        answer["clientToken"] = request["clientToken"]
    return answer


def score_with(client: SIEClient, timeout_s: float) -> Callable[[str, set[str]], dict[str, float]]:
    def score(text: str, labels: set[str]) -> dict[str, float]:
        scores = {}
        if UNSAFE in labels:
            result = client.extract(MODEL, {"text": text}, labels=["safe", UNSAFE], provision_timeout_s=timeout_s)
            scores[UNSAFE] = label_score(result, UNSAFE)
        if labels - {UNSAFE}:
            options = {"classification_task": "prompt_toxicity", "multi_label": True, "threshold": 0}
            result = client.extract(
                MODEL, {"text": text}, labels=list(HARM_LABELS), options=options, provision_timeout_s=timeout_s
            )
            scores |= {label: label_score(result, label) for label in labels - {UNSAFE}}
        return scores

    return score


def not_scored(error: Exception) -> Refused:
    """A comment that SIE did not score is an error, never a low score."""
    if isinstance(error, RateLimitError):
        return Refused(429, "RESOURCE_EXHAUSTED", f"SIE's rate limit is reached: {error}")
    if not isinstance(error, RequestError):
        return Refused(503, "UNAVAILABLE", f"SIE did not score the comment: {error}")
    if error.status_code in (401, 402, 403):
        return Refused(403, "PERMISSION_DENIED", f"SIE refused the key: {error}")
    return Refused(400, "INVALID_ARGUMENT", f"SIE refused the comment: {error}")


def handler(
    score: Callable[[str, set[str]], Mapping[str, float]], scales: Mapping[str, Scale] | None
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if path_of(self.path) != "/$discovery/rest":
                return self.refuse(Refused(404, "NOT_FOUND", "Not found."))
            root = f"http://{self.headers.get('Host', 'localhost')}/"
            self.answer(200, {**DISCOVERY, "rootUrl": root, "baseUrl": root})

        def do_POST(self) -> None:
            if self.headers.get("Origin"):
                # Any web page could otherwise spend the credits of this machine's key.
                self.close_connection = True
                return self.refuse(Refused(403, "PERMISSION_DENIED", "Requests from a browser are not served."))
            if not self.headers.get("Content-Length", "").isdigit():
                self.close_connection = True
                return self.refuse(Refused(411, "INVALID_ARGUMENT", "The request needs a Content-Length."))
            size = int(self.headers["Content-Length"])
            if size > MAX_BODY_BYTES:
                self.close_connection = True
                return self.refuse(Refused(413, "INVALID_ARGUMENT", "The request is too large."))
            body = self.rfile.read(size)
            if path_of(self.path) != "/v1alpha1/comments:analyze":
                return self.refuse(Refused(404, "NOT_FOUND", "Only comments:analyze is served."))
            try:
                self.answer(200, analyze(json.loads(body), score, scales))
            except Refused as refused:
                self.refuse(refused)
            except ValueError:
                self.refuse(Refused(400, "INVALID_ARGUMENT", "The body is not valid JSON."))
            except (SIEError, RuntimeError) as error:
                name = getattr(error, "code", None) or type(error).__name__
                print(f"SIE did not score a comment: {name}", file=sys.stderr, flush=True)
                self.refuse(not_scored(error))

        def refuse(self, refused: Refused) -> None:
            self.answer(refused.code, refused.body)

        def answer(self, code: int, body: dict[str, Any]) -> None:
            payload = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=UTF-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            """The request line holds the caller's Perspective key."""

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    scores = parser.add_mutually_exclusive_group(required=True)
    scores.add_argument("--scored", type=Path, help="the .scored.csv file that threshold.py wrote")
    scores.add_argument("--raw", action="store_true", help="return GLiGuard's own scores")
    parser.add_argument("--host", default="127.0.0.1", help="the endpoint asks for no key: open it to trusted callers")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--timeout", type=float, default=30, help="seconds to wait for SIE")
    args = parser.parse_args()

    scales = None if args.raw else read_scales(args.scored)
    for attribute in scales or SERVED_ATTRIBUTES:
        source = f"GLiGuard's {label_of(attribute)} score"
        print(f"{attribute}: {source}" + (f", scaled on {len(scales[attribute].old)} comments" if scales else ""))
    with SIEClient(timeout_s=args.timeout) as client:
        server = ThreadingHTTPServer((args.host, args.port), handler(score_with(client, args.timeout), scales))
        print(f"Listening on http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
