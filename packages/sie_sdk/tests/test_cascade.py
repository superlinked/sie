"""Two-stage decisions: which inputs reach the second model, and what the caller is told about each."""

import asyncio
from typing import Any

import pytest
from sie_sdk.cascade import cascade_decisions, cascade_decisions_async
from sie_sdk.client.errors import InputTooLongError, RequestError, ServerError

QUESTIONS: Any = {
    "spam": {"band": (0.2, 0.8), "instructions": "Is it advertising?"},
    "abuse": {"band": (0.4, 0.6), "instructions": "Is it an insult?"},
    "length": {},
}
STAGES: Any = {"first_model": "acme/policy", "second_model": "acme/reader"}


class Client:
    """Both models: the first scores by ``scores[text]``, the second says 0.99 and counts 10 tokens per call."""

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
        if input in self.second:
            raise self.second[input]
        answers = [{"type": "predicate", "name": name, "probability": 0.99} for name in names]
        return {"model": model, "answers": answers, "usage": {"input_tokens": 10}}

    def _first(self, text: str, names: list[str]) -> dict[str, Any]:
        scores = self.scores[text]
        if isinstance(scores, str):
            return {"error": {"code": scores, "message": "cannot read it"}}
        return {
            "answers": [
                {"type": score, "name": name}
                if isinstance(score, str)
                else {"type": "predicate", "name": name, "probability": score}
                for name, score in zip(names, scores, strict=True)
            ]
        }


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
