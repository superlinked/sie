from __future__ import annotations

import csv
import http.client
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from sie_sdk.client.errors import ProvisioningError, RateLimitError, RequestError

import serve
from serve import Scale

RECORDED = json.loads((Path(__file__).parent / "recorded" / "sie.json").read_text(encoding="utf-8"))
FRIENDLY, INSULTING, THREATENING = RECORDED
ANALYZE = "/v1alpha1/comments:analyze?key=an-old-perspective-key"


class RecordedClient:
    """Answers `extract` with what a server answered for the same text and labels."""

    def __init__(self) -> None:
        self.calls = 0
        self.failure: Exception | None = None

    def extract(self, _model: str, item: dict[str, str], *, labels: list[str], **_: Any) -> dict[str, Any]:
        self.calls += 1
        if self.failure:
            raise self.failure
        return RECORDED[item["text"]]["unsafe" if labels == ["safe", "unsafe"] else "harms"]


@pytest.fixture
def client() -> RecordedClient:
    return RecordedClient()


@pytest.fixture
def post(client: RecordedClient) -> Iterator[Callable[..., tuple[int, dict[str, Any]]]]:
    servers = []

    def send(
        body: Any, *, scales: dict[str, Scale] | None = None, path: str = ANALYZE, headers: dict[str, str] | None = None
    ) -> tuple[int, dict[str, Any]]:
        score = serve.score_with(client, 1)  # ty: ignore[invalid-argument-type]
        server = ThreadingHTTPServer(("127.0.0.1", 0), serve.handler(score, scales))
        servers.append(server)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", data, headers or {})
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status, json.load(answer)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    yield send
    for server in servers:
        server.shutdown()
        server.server_close()


def ask(text: str, *attributes: str, **fields: Any) -> dict[str, Any]:
    return {"comment": {"text": text}, "requestedAttributes": {name: {} for name in attributes}, **fields}


def value(answer: dict[str, Any], attribute: str) -> float:
    return answer["attributeScores"][attribute]["summaryScore"]["value"]


def test_an_answer_has_perspectives_format(post: Callable) -> None:
    status, answer = post(ask(INSULTING, "TOXICITY", "THREAT", languages=["en"], clientToken="c-1", doNotStore=True))
    assert status == 200
    assert answer["languages"] == ["en"]
    assert answer["clientToken"] == "c-1"
    assert set(answer["attributeScores"]) == {"TOXICITY", "THREAT"}
    toxicity = answer["attributeScores"]["TOXICITY"]
    assert toxicity["summaryScore"]["type"] == "PROBABILITY"
    assert toxicity["spanScores"] == [{"begin": 0, "end": len(INSULTING), "score": toxicity["summaryScore"]}]


@pytest.mark.parametrize("languages", ["en", "en-US", ["en-GB"], [], None])
def test_english_is_read_in_every_form_that_callers_send(post: Callable, languages: Any) -> None:
    status, answer = post(ask(FRIENDLY, "TOXICITY", languages=languages))
    assert status == 200
    assert answer["languages"][0].startswith("en")


def test_a_refused_language_is_named_where_perspective_names_it(post: Callable) -> None:
    detail = post(ask(FRIENDLY, "TOXICITY", languages=["fi"]))[1]["error"]["details"][0]
    assert detail["errorType"] == "LANGUAGE_NOT_SUPPORTED_BY_ATTRIBUTE"
    assert detail["languageNotSupportedByAttributeError"] == {"requestedLanguages": ["fi"], "attribute": "TOXICITY"}


def test_a_base_address_may_end_in_a_slash(post: Callable) -> None:
    assert post(ask(FRIENDLY, "TOXICITY"), path="/" + ANALYZE)[0] == 200


def test_a_body_of_unknown_length_is_refused(client: RecordedClient) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.handler(serve.score_with(client, 1), None))  # ty: ignore[invalid-argument-type]
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    connection.request("POST", ANALYZE, iter([b"{}"]), encode_chunked=True)
    assert connection.getresponse().status == 411
    connection.close()
    server.shutdown()
    server.server_close()


def test_a_span_ends_in_utf_16_units() -> None:
    answer = serve.analyze(ask("ok \U0001f600", "TOXICITY"), lambda *_: {"unsafe": 0.5}, None)
    assert answer["attributeScores"]["TOXICITY"]["spanScores"][0]["end"] == 5


def test_the_scores_tell_the_recorded_comments_apart(post: Callable) -> None:
    friendly = post(ask(FRIENDLY, "TOXICITY", "THREAT"))[1]
    insulting = post(ask(INSULTING, "TOXICITY"))[1]
    threatening = post(ask(THREATENING, "THREAT"))[1]
    assert value(friendly, "TOXICITY") < 0.01
    assert value(insulting, "TOXICITY") > 0.9
    assert value(friendly, "THREAT") < 0.01
    assert value(threatening, "THREAT") > 0.5


def test_one_call_is_made_for_each_kind_of_score(client: RecordedClient, post: Callable) -> None:
    post(ask(FRIENDLY, "TOXICITY", "INSULT", "PROFANITY", "SEVERE_TOXICITY"))
    assert client.calls == 1
    post(ask(FRIENDLY, "THREAT", "IDENTITY_ATTACK", "SEXUALLY_EXPLICIT"))
    assert client.calls == 2
    post(ask(FRIENDLY, "TOXICITY", "THREAT"))
    assert client.calls == 4


def test_a_scale_keeps_the_share_that_an_old_threshold_flagged() -> None:
    old = [index / 100 for index in range(100)]
    new = [0.9 + index / 1000 for index in range(100)]
    scale = Scale.fit(zip(new, reversed(old), strict=True))
    for threshold in (0.1, 0.5, 0.8):
        assert sum(scale(score) >= threshold for score in new) == sum(score >= threshold for score in old)
    assert scale(0.0) == 0.0
    assert scale(1.0) == 0.99


def test_the_scales_come_from_the_scored_file(post: Callable, tmp_path: Path) -> None:
    source = tmp_path / "comments.scored.csv"
    with source.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "TOXICITY", "THREAT", "INSULT", "sie:unsafe"])
        writer.writerows([["a", 0.1, 0.1, "", 0.0], ["b", 0.4, 0.1, "", 0.5], ["c", 0.7, 0.1, "", 0.9]])
    scales = serve.read_scales(source)
    assert set(scales) == {"TOXICITY"}
    assert value(post(ask(INSULTING, "TOXICITY"), scales=scales)[1], "TOXICITY") == 0.7
    status, answer = post(ask(INSULTING, "THREAT"), scales=scales)
    assert status == 400
    assert "no scores for the attribute THREAT" in answer["error"]["message"]


def test_a_file_without_scores_stops_the_start(tmp_path: Path) -> None:
    source = tmp_path / "comments.csv"
    source.write_text("text,TOXICITY\nhello,0.1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"Run threshold\.py on it first"):
        serve.read_scales(source)


@pytest.mark.parametrize("settings", [{}, None, {"scoreThreshold": None, "scoreType": None}, {"scoreThreshold": 0}])
def test_every_score_is_returned_without_a_threshold(post: Callable, settings: Any) -> None:
    status, answer = post({**ask(FRIENDLY), "requestedAttributes": {"TOXICITY": settings}})
    assert status == 200
    assert set(answer["attributeScores"]) == {"TOXICITY"}


@pytest.mark.parametrize("least", [{}, [], [1], "", "high", "nan", "inf", True, False, float("nan"), 10**400])
def test_a_threshold_that_is_no_number_is_refused(client: RecordedClient, post: Callable, least: Any) -> None:
    status, answer = post({**ask(FRIENDLY), "requestedAttributes": {"TOXICITY": {"scoreThreshold": least}}})
    assert status == 400
    assert "scoreThreshold of TOXICITY must be a number" in answer["error"]["message"]
    assert client.calls == 0


@pytest.mark.parametrize("least", [0.9, "0.9"])
def test_a_score_below_the_requested_threshold_is_left_out(post: Callable, least: Any) -> None:
    request = ask(FRIENDLY, "TOXICITY", "THREAT")
    request["requestedAttributes"]["TOXICITY"] = {"scoreThreshold": least}
    assert set(post(request)[1]["attributeScores"]) == {"THREAT"}


@pytest.mark.parametrize(
    ("request_body", "message"),
    [
        (ask(FRIENDLY, "TOXICITY", "FLIRTATION"), "no score for the attribute FLIRTATION"),
        (ask(FRIENDLY, "TOXICITY", languages=["de"]), "does not support request languages: de"),
        (ask(FRIENDLY, "TOXICITY", languages=["en", "es"]), "does not support request languages: es"),
        (ask(FRIENDLY, "TOXICITY", languages={"en": 1}), "list of language codes"),
        (ask(FRIENDLY, "TOXICITY", languages={}), "list of language codes"),
        (ask("  ", "TOXICITY"), "Comment must be non-empty"),
        (ask(FRIENDLY), "at least one attribute"),
        ([], "Comment must be non-empty"),
        (b"{", "not valid JSON"),
        ({**ask(FRIENDLY), "requestedAttributes": {"TOXICITY": "x"}}, "settings of TOXICITY must be an object"),
        ({**ask(FRIENDLY), "requestedAttributes": {"TOXICITY": ["x"]}}, "settings of TOXICITY must be an object"),
        (
            {"comment": {"text": FRIENDLY}, "requestedAttributes": {"TOXICITY": {"scoreType": "PERCENTILE"}}},
            "Only the scoreType PROBABILITY",
        ),
    ],
)
def test_what_cannot_be_answered_is_refused_before_a_call(
    client: RecordedClient, post: Callable, request_body: Any, message: str
) -> None:
    status, answer = post(request_body)
    assert status == 400
    assert answer["error"]["status"] == "INVALID_ARGUMENT"
    assert message in answer["error"]["message"]
    assert client.calls == 0


@pytest.mark.parametrize(
    ("failure", "status", "name"),
    [
        (RateLimitError("slow down"), 429, "RESOURCE_EXHAUSTED"),
        (RequestError("no credit", code="insufficient_credits", status_code=402), 403, "PERMISSION_DENIED"),
        (RequestError("split the text", code="INVALID_INPUT", status_code=400), 400, "INVALID_ARGUMENT"),
        (ProvisioningError("still starting"), 503, "UNAVAILABLE"),
        (RuntimeError("INFERENCE_ERROR: failed"), 503, "UNAVAILABLE"),
    ],
)
def test_a_comment_without_a_score_is_an_error_and_is_not_printed(
    client: RecordedClient,
    post: Callable,
    capfd: pytest.CaptureFixture[str],
    failure: Exception,
    status: int,
    name: str,
) -> None:
    client.failure = failure
    code, answer = post(ask(INSULTING, "TOXICITY"))
    assert (code, answer["error"]["code"], answer["error"]["status"]) == (status, status, name)
    printed = "".join(capfd.readouterr())
    assert INSULTING not in printed
    assert "an-old-perspective-key" not in printed


def test_a_web_page_cannot_spend_the_credits(client: RecordedClient, post: Callable) -> None:
    assert post(ask(FRIENDLY, "TOXICITY"), headers={"Origin": "https://example.com"})[0] == 403
    assert client.calls == 0


def test_only_perspectives_two_addresses_are_served(post: Callable) -> None:
    assert post(ask(FRIENDLY, "TOXICITY"), path="/v1alpha1/comments:suggestscore")[0] == 404
    assert post(None, path="/other")[0] == 404
    # Google's clients ask for the document with either spelling.
    for path in ("/$discovery/rest?version=v1alpha1", "/%24discovery/rest?version=v1alpha1"):
        status, document = post(None, path=path)
        assert status == 200
        assert document["rootUrl"].startswith("http://127.0.0.1:")
        assert document["resources"]["comments"]["methods"]["analyze"]["httpMethod"] == "POST"
