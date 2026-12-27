"""Two-stage decisions: which inputs reach the second model, and what the caller is told about each."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from sie_sdk.cascade import cascade_decisions, cascade_decisions_async, fit_second_look
from sie_sdk.client.errors import InputTooLongError, RequestError, ServerError, SIEConnectionError

QUESTIONS: Any = {
    "spam": {"band": (0.2, 0.8), "instructions": "Is it advertising?"},
    "abuse": {"band": (0.4, 0.6), "instructions": "Is it an insult?"},
    "length": {},
}
STAGES: Any = {"first_model": "acme/policy", "second_model": "acme/reader"}
SHARED: Any = json.loads((Path(__file__).parents[2] / "wire-fixtures" / "cascade.json").read_text(encoding="utf-8"))


class Client:
    """Both models: the first scores by ``scores[text]``, the second by ``second[text]``, else 0.99, at 10 tokens."""

    def __init__(self, scores: dict[str, Any], second: dict[str, Any] | None = None) -> None:
        self.scores, self.second = scores, second or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def decisions(self, model: str, input: str | None = None, **kwargs: Any) -> Any:
        self.calls.append((model, {"input": input, **kwargs}))
        names = [question["name"] for question in kwargs["questions"]]
        if model == "acme/policy":
            results = [self._first(entry["input"], names) for entry in kwargs["inputs"]]
            return {"model": model, "version": "v7", "results": results, "usage": {"input_tokens": len(results)}}
        assert input is not None
        said = self.second.get(input, 0.99)
        if isinstance(said, BaseException):
            raise said
        if isinstance(said, dict):
            return said
        return {"model": model, "answers": [self._answer(name, said) for name in names], "usage": {"input_tokens": 10}}

    def _first(self, text: str, names: list[str]) -> dict[str, Any]:
        scores = self.scores[text]
        if isinstance(scores, str):
            return {"error": {"code": scores, "message": "cannot read it"}}
        return {"answers": [self._answer(name, score) for name, score in zip(names, scores, strict=True)]}

    @staticmethod
    def _answer(name: str, said: float | str) -> dict[str, Any]:
        if isinstance(said, str):
            return {"type": said, "name": name}
        return {"type": "predicate", "name": name, "probability": said}


class AsyncClient(Client):
    async def decisions(self, *args: Any, **kwargs: Any) -> Any:  # ty: ignore[invalid-method-override]
        await asyncio.sleep(0)
        return super().decisions(*args, **kwargs)


@pytest.fixture(params=["sync", "async"])
def run(request: pytest.FixtureRequest) -> Any:
    """Run the cascade with either client; returns the outcome and the calls made."""

    def call(scores: dict[str, Any], second: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        inputs = kwargs.pop("inputs", [{"input": text} for text in scores])
        options = {"questions": QUESTIONS, **STAGES, **kwargs}
        if request.param == "sync":
            client = Client(scores, second)
            return cascade_decisions(client, inputs, **options), client.calls  # ty: ignore[invalid-argument-type]
        client = AsyncClient(scores, second)
        return asyncio.run(cascade_decisions_async(client, inputs, **options)), client.calls  # ty: ignore[invalid-argument-type]

    return call


def test_only_uncertain_questions_reach_the_second_model(run: Any) -> None:
    outcome, calls = run({"sure": [0.95, 0.1, 0.5], "one": [0.5, 0.1, 0.5], "both": [0.2, 0.6, 0.5]})
    assert [[answer["stage"] for answer in result.values()] for result in outcome["results"]] == [
        ["first", "first", "first"],
        ["second", "first", "first"],
        ["second", "second", "first"],
    ]
    assert outcome["results"][1]["spam"] == {
        "stage": "second",
        "answer": {"type": "predicate", "name": "spam", "probability": 0.99},
        "first_probability": 0.5,
    }
    seconds = {call["input"]: call["questions"] for model, call in calls if model == "acme/reader"}
    assert seconds == {
        "one": [{"type": "predicate", "name": "spam", "instructions": "Is it advertising?"}],
        "both": [
            {"type": "predicate", "name": "spam", "instructions": "Is it advertising?"},
            {"type": "predicate", "name": "abuse", "instructions": "Is it an insult?"},
        ],
    }


def test_the_cost_of_each_stage_is_reported(run: Any) -> None:
    outcome, _ = run({"sure": [0.95, 0.1, 0.5], "one": [0.5, 0.1, 0.5], "two": [0.5, 0.1, 0.5]})
    assert outcome["first"] == {"calls": 1, "inputs": 3, "input_tokens": 3, "versions": ["v7"]}
    assert outcome["second"] == {"calls": 2, "inputs": 2, "input_tokens": 20, "versions": []}


def test_an_input_too_long_for_the_first_model_goes_to_the_second(run: Any) -> None:
    outcome, _ = run({"long": "INPUT_TOO_LONG"})
    [result] = outcome["results"]
    assert result["spam"] == {
        "stage": "second",
        "answer": {"type": "predicate", "name": "spam", "probability": 0.99},
    }
    # A question without instructions cannot be asked of the second model.
    assert result["length"] == {"stage": "none", "error": {"code": "INPUT_TOO_LONG", "message": "cannot read it"}}


def test_an_input_the_first_model_cannot_read_for_another_reason_is_not_scored(run: Any) -> None:
    outcome, calls = run({"bad": "INVALID_INPUT"})
    assert {answer["stage"] for answer in outcome["results"][0].values()} == {"none"}
    assert len(calls) == 1


def test_a_refusal_goes_to_the_second_model_and_a_label_that_does_not_apply_stays(run: Any) -> None:
    outcome, _ = run({"text": ["refusal", "not_applicable", 0.5]})
    [result] = outcome["results"]
    assert result["spam"]["stage"] == "second"
    assert result["abuse"] == {"stage": "first", "answer": {"type": "not_applicable", "name": "abuse"}}


def test_an_uncertain_input_too_long_for_the_second_model_is_not_scored(run: Any) -> None:
    outcome, _ = run({"text": [0.5, 0.1, 0.5]}, {"text": InputTooLongError("too long", model="acme/reader")})
    [result] = outcome["results"]
    assert result["spam"] == {
        "stage": "none",
        "error": {"code": "INPUT_TOO_LONG", "message": "too long"},
        "first_probability": 0.5,
    }
    assert result["abuse"]["stage"] == "first"
    assert outcome["second"]["calls"] == 1


@pytest.mark.parametrize("error", [ServerError("down", "X", 500), RequestError("no", "INVALID_INPUT", 400)])
def test_any_other_failure_is_raised(run: Any, error: Exception) -> None:
    with pytest.raises(type(error)):
        run({"text": [0.5, 0.1, 0.5]}, {"text": error})


def test_inputs_beyond_one_request_are_split_and_keep_their_order(run: Any) -> None:
    scores = {str(i): [0.5 if i == 600 else 0.9, 0.1, 0.5] for i in range(1000)}
    outcome, calls = run(scores)
    assert [len(call["inputs"]) for model, call in calls if model == "acme/policy"] == [512, 488]
    assert [i for i, result in enumerate(outcome["results"]) if result["spam"]["stage"] == "second"] == [600]


def test_segments_and_options_reach_the_calls(run: Any) -> None:
    _, calls = run(
        {"text": [0.5, 0.1, 0.5]},
        inputs=[{"input": "text", "segment": "chat"}],
        first_lora_adapter="policy-v2",
        second_lora_adapter=None,
        gpu="l4",
    )
    first, second = calls[0][1], calls[1][1]
    assert first["inputs"] == [{"input": "text", "segment": "chat"}]
    assert (first["lora_adapter"], first["gpu"]) == ("policy-v2", "l4")
    assert (second["lora_adapter"], second["gpu"]) == (None, "l4")


def test_no_inputs_make_no_calls(run: Any) -> None:
    outcome, calls = run({})
    assert (outcome["results"], calls) == ([], [])


@pytest.mark.parametrize(
    ("questions", "match"),
    [
        ({}, "at least one question"),
        ({"spam": {"band": (0.8, 0.2), "instructions": "x"}}, "low <= high"),
        ({"spam": {"band": (0.2, 1.2), "instructions": "x"}}, "low <= high"),
        ({"spam": {"band": (0.2, 0.8)}}, "needs instructions"),
    ],
)
def test_a_malformed_question_is_refused_before_any_call(run: Any, questions: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        run({"text": [0.5]}, questions=questions)


@pytest.mark.parametrize("max_concurrency", [0, -1])
def test_no_concurrency_is_refused_before_any_call(run: Any, max_concurrency: int) -> None:
    # The client has no scores, so a call would fail with KeyError.
    with pytest.raises(ValueError, match="max_concurrency"):
        run({}, inputs=[{"input": "text"}], max_concurrency=max_concurrency)


def _failure(spec: Any) -> Any:
    if not isinstance(spec, dict):
        return spec
    if spec["error"] == "ServerError":
        return ServerError(spec["message"], spec["code"], 500)
    return {"InputTooLongError": InputTooLongError, "SIEConnectionError": SIEConnectionError}[spec["error"]](
        spec["message"]
    )


@pytest.mark.parametrize("case", SHARED["cascade"], ids=lambda case: case["name"])
def test_second_look_shared_cases(run: Any, case: Any) -> None:
    said = case["inputs"]
    options = {"on_second_error": case["on_second_error"]} if "on_second_error" in case else {}
    outcome, calls = run(
        {text: models["first"] for text, models in said.items()},
        {text: _failure(models["second"]) for text, models in said.items() if "second" in models},
        questions=case["questions"],
        **options,
    )
    for result in outcome["results"]:
        for found in result.values():
            if "answer" in found:
                found["answer"] = found["answer"].get("probability", found["answer"]["type"])
            if "score" in found:
                found["score"] = pytest.approx(found["score"], abs=1e-6)
    assert dict(zip(said, outcome["results"], strict=True)) == case["results"]
    seconds = [
        [call["input"], [q["name"] for q in call["questions"]]] for model, call in calls if model == "acme/reader"
    ]
    assert sorted(seconds) == sorted(case["calls"])
    assert outcome["second"]["calls"] == len(case["calls"])
    assert outcome["second"]["inputs"] == len({text for text, _ in case["calls"]})


@pytest.mark.parametrize("case", SHARED["questions_refused"], ids=lambda case: case["match"])
def test_a_malformed_combine_is_refused_before_any_call(run: Any, case: Any) -> None:
    # The client has no scores, so a call would fail with KeyError.
    with pytest.raises(ValueError, match=case["match"]):
        run({}, inputs=[{"input": "text"}], questions={"threat": case["question"]})


@pytest.mark.parametrize("case", SHARED["fit"], ids=lambda case: case["name"])
def test_fit_second_look_shared_cases(case: Any) -> None:
    look = fit_second_look(case["first"], case["second"], read_share=case["read_share"], flag_share=case["flag_share"])
    assert list(look["band"]) == case["band"]
    assert look["combine"] == pytest.approx(case["combine"], abs=1e-6)


@pytest.mark.parametrize("case", SHARED["fit_refused"], ids=lambda case: case["match"])
def test_fit_second_look_refuses_what_gives_no_limits(case: Any) -> None:
    with pytest.raises(ValueError, match=case["match"]):
        fit_second_look(case["first"], case["second"], read_share=case["read_share"], flag_share=case["flag_share"])


def test_a_share_of_whole_inputs_is_not_rounded_down() -> None:
    scores = [(i + 0.5) / 100 for i in range(100)]
    look = fit_second_look(scores, scores, read_share=0.57, flag_share=0.29)
    assert sum(score >= look["band"][0] for score in scores) == 57
    assert sum(score > look["combine"]["first_limit"] for score in scores) == 29


def test_fitted_limits_keep_their_shares_on_the_inputs_they_were_fitted_on(run: Any) -> None:
    texts = [str(i) for i in range(200)]
    first = [((i * 37) % 200 + 0.5) / 200 for i in range(200)]
    second = [((i * 83 + 11) % 200 + 0.5) / 200 for i in range(200)]
    look = fit_second_look(first, second, read_share=0.1, flag_share=0.05)
    outcome, _ = run(
        {text: [score] for text, score in zip(texts, first, strict=True)},
        dict(zip(texts, second, strict=True)),
        # As read back from a file.
        questions={"threat": {"instructions": "Is it a threat?", **json.loads(json.dumps(look))}},
    )
    assert outcome["second"]["inputs"] == 20
    assert sum(result["threat"]["flagged"] for result in outcome["results"]) == 10


@pytest.mark.parametrize("kind", [Client, AsyncClient])
def test_the_second_stage_can_have_its_own_client_and_options(kind: Any) -> None:
    client, other = kind({"text": [0.5]}), kind({}, {"text": 0.7})
    options: Any = {
        "questions": {"spam": QUESTIONS["spam"]},
        **STAGES,
        "second_client": other,
        "second_options": {"provision_timeout_s": 5},
        "provision_timeout_s": 60,
        "gpu": "l4",
    }
    ask = client.decisions

    def change_and_ask(*args: Any, **kwargs: Any) -> Any:
        options["second_options"].clear()  # The caller can change its own options between the calls.
        return ask(*args, **kwargs)

    client.decisions = change_and_ask
    if kind is Client:
        outcome = cascade_decisions(client, [{"input": "text"}], **options)
    else:
        outcome = asyncio.run(cascade_decisions_async(client, [{"input": "text"}], **options))
    assert outcome["results"][0]["spam"]["answer"]["probability"] == 0.7
    [(model, first)], [(second_model, second)] = client.calls, other.calls
    assert (model, first["provision_timeout_s"], first["gpu"]) == ("acme/policy", 60, "l4")
    assert (second_model, second["provision_timeout_s"], second["gpu"]) == ("acme/reader", 5, "l4")


UNREADABLE = {"code": "INVALID_RESPONSE", "message": "unreadable decisions response"}


@pytest.mark.parametrize(
    ("said", "raised", "second_error"),
    [
        ({"answers": [], "usage": {"input_tokens": 1}}, RequestError, UNREADABLE),
        ({"answers": [{"type": "predicate", "name": "spam", "probability": 0.9}]}, RequestError, UNREADABLE),
        ({"answers": [{}], "usage": {"input_tokens": 1}}, RequestError, UNREADABLE),
        (
            {"answers": [{"type": "predicate", "probability": None}], "usage": {"input_tokens": 1}},
            RequestError,
            UNREADABLE,
        ),
        ({"answers": [{"type": "refusal"}], "usage": {"input_tokens": None}}, RequestError, UNREADABLE),
        ({"answers": [None], "usage": {"input_tokens": 1}}, RequestError, UNREADABLE),
        (
            {"answers": [{"type": "predicate", "probability": "0.9"}], "usage": {"input_tokens": 1}},
            RequestError,
            UNREADABLE,
        ),
        (
            {"answers": [{"type": "predicate", "probability": float("nan")}], "usage": {"input_tokens": 1}},
            RequestError,
            UNREADABLE,
        ),
        (
            {"answers": [{"type": "predicate", "probability": True}], "usage": {"input_tokens": 1}},
            RequestError,
            UNREADABLE,
        ),
        (
            {"answers": [{"type": "refusal"}, {"type": "refusal"}], "usage": {"input_tokens": 1}},
            RequestError,
            UNREADABLE,
        ),
        ({"answers": [{"type": "refusal"}], "usage": 5}, RequestError, UNREADABLE),
        (RequestError("no", 7, 400), RequestError, {"code": "RequestError", "message": "no"}),
    ],
)
def test_an_unreadable_second_reply_is_kept_or_raised(
    run: Any, said: Any, raised: type[Exception], second_error: dict[str, str]
) -> None:
    outcome, _ = run({"text": [0.5, 0.1, 0.5]}, {"text": said}, on_second_error="first")
    assert outcome["results"][0]["spam"]["stage"] == "first"
    assert outcome["results"][0]["spam"]["second_error"] == second_error
    with pytest.raises(raised):
        run({"text": [0.5, 0.1, 0.5]}, {"text": said})


@pytest.mark.parametrize(
    "raised",
    [
        asyncio.CancelledError(),
        TypeError("unexpected keyword argument"),
        RequestError("refused before it was sent", "INVALID_INPUT"),
    ],
)
def test_only_a_failed_call_is_a_second_error(run: Any, raised: BaseException) -> None:
    with pytest.raises(type(raised)):
        run({"text": [0.5, 0.1, 0.5]}, {"text": raised}, on_second_error="first")


@pytest.mark.parametrize(("choice", "field"), [("raise", "error"), ("first", "second_error")])
def test_two_results_share_no_error(run: Any, choice: str, field: str) -> None:
    outcome, _ = run({"text": [0.5, 0.5, 0.5]}, {"text": InputTooLongError("too long")}, on_second_error=choice)
    [result] = outcome["results"]
    assert result["spam"][field] == result["abuse"][field]
    assert result["spam"][field] is not result["abuse"][field]


def test_combine_of_none_is_no_combine(run: Any) -> None:
    questions = {name: {**QUESTIONS[name], "combine": None} for name in ("spam", "abuse")}
    outcome, _ = run({"text": [0.5, 0.5]}, questions=questions)
    assert outcome["second"]["calls"] == 1
    assert "flagged" not in outcome["results"][0]["spam"]


@pytest.mark.parametrize("name", ["model", "input", "inputs", "questions", "lora_adapter"])
def test_second_options_cannot_replace_the_question(run: Any, name: str) -> None:
    with pytest.raises(ValueError, match=f"second_options cannot set {name}$"):
        run({}, inputs=[{"input": "text"}], second_options={name: "x"}, on_second_error="first")


def test_an_unknown_choice_for_second_errors_is_refused_before_any_call(run: Any) -> None:
    with pytest.raises(ValueError, match="on_second_error"):
        run({}, inputs=[{"input": "text"}], on_second_error="ignore")
