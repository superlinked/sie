"""Two-stage decisions: a cheap model scores every input, a slower one reads only the uncertain ones.

Both stages are ``POST /v1/decisions`` calls, so nothing is configured on the server. The first model has fixed
questions and scores many inputs per request. The second reads each question's ``instructions``, one input per request.

Example:
    >>> from sie_sdk.cascade import cascade_decisions
    >>> outcome = cascade_decisions(
    ...     client,
    ...     [{"input": "Buy cheap watches now!"}, {"input": "See you at noon."}],
    ...     questions={"spam": {"band": (0.2, 0.8), "instructions": "Is the message unsolicited advertising?"}},
    ...     first_model="acme/policy-classifier",
    ...     second_model="acme/rule-reader",
    ... )
    >>> [result["spam"]["stage"] for result in outcome["results"]]
    ['first', 'first']
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from typing_extensions import NotRequired, TypedDict

from sie_sdk.client._lora import LORA_UNSET, UnsetLora
from sie_sdk.client.async_ import SIEAsyncClient
from sie_sdk.client.errors import RequestError
from sie_sdk.client.sync import SIEClient
from sie_sdk.types import (
    DecisionAnswer,
    DecisionBatchResult,
    DecisionInput,
    DecisionInputError,
    DecisionResult,
    PredicateQuestion,
)

# Limits of one /v1/decisions request.
_MAX_INPUTS = 512
_MAX_ANSWERS = 16_384
_TOO_LONG = "INPUT_TOO_LONG"


class CascadeQuestion(TypedDict):
    """How one question of the first model is routed.

    A first-stage probability inside ``band`` (both ends included) sends the input to the second model, which reads
    ``instructions``. So does an input the first model finds too long or declines. Without ``instructions`` the
    question is only ever asked of the first model.
    """

    band: NotRequired[tuple[float, float]]
    instructions: NotRequired[str]


class CascadeAnswer(TypedDict):
    """The answer to one question about one input.

    ``stage`` is ``"none"`` when neither model could answer: ``error`` then says why and there is no ``answer``.
    ``first_probability`` is what the first model said of an input that went to the second.
    """

    stage: Literal["first", "second", "none"]
    answer: NotRequired[DecisionAnswer]
    error: NotRequired[DecisionInputError]
    first_probability: NotRequired[float]


class CascadeStage(TypedDict):
    """What one stage cost. ``versions`` are the versions of the weights that answered, for a model that has them."""

    calls: int
    inputs: int
    input_tokens: int
    versions: list[str]


class CascadeResult(TypedDict):
    """One mapping from question name to answer per input, in input order, and what each stage cost."""

    results: list[dict[str, CascadeAnswer]]
    first: CascadeStage
    second: CascadeStage


class _Cascade:
    """Which calls to make and what their answers mean; makes no request itself."""

    def __init__(
        self, inputs: Sequence[DecisionInput], questions: Mapping[str, CascadeQuestion], max_concurrency: int
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if not questions:
            raise ValueError("questions must name at least one question of the first model")
        for name, question in questions.items():
            band, instructions = question.get("band"), question.get("instructions")
            if band is not None and not (len(band) == 2 and 0.0 <= band[0] <= band[1] <= 1.0):
                raise ValueError(f"the band of {name!r} must be (low, high) with 0 <= low <= high <= 1")
            if band is not None and not instructions:
                raise ValueError(f"{name!r} has a band, so it needs instructions for the second model")
        self.inputs, self.questions = list(inputs), dict(questions)
        size = max(1, min(_MAX_INPUTS, _MAX_ANSWERS // len(self.questions)))
        self.chunks = [range(i, min(i + size, len(self.inputs))) for i in range(0, len(self.inputs), size)]
        self.first_questions: list[PredicateQuestion] = [{"type": "predicate", "name": name} for name in self.questions]
        self.results: list[dict[str, CascadeAnswer]] = [{} for _ in self.inputs]
        self.open: dict[int, list[str]] = {}
        self.first: CascadeStage = {"calls": 0, "inputs": 0, "input_tokens": 0, "versions": []}
        self.second: CascadeStage = {"calls": 0, "inputs": 0, "input_tokens": 0, "versions": []}

    def chunk(self, positions: range) -> list[DecisionInput]:
        return [self.inputs[i] for i in positions]

    def take_first(self, positions: range, reply: DecisionBatchResult) -> None:
        self._count(self.first, reply, len(positions))
        for i, entry in zip(positions, reply["results"], strict=True):
            error = entry.get("error")
            if error is not None:
                for name in self.questions:
                    self._route(i, name, {"stage": "none", "error": error}, uncertain=error["code"] == _TOO_LONG)
                continue
            for name, answer in zip(self.questions, entry["answers"], strict=True):
                result: CascadeAnswer = {"stage": "first", "answer": answer}
                uncertain, band = answer["type"] == "refusal", self.questions[name].get("band")
                if answer["type"] == "predicate" and band is not None and band[0] <= answer["probability"] <= band[1]:
                    uncertain, result["first_probability"] = True, answer["probability"]
                self._route(i, name, result, uncertain=uncertain)

    def _route(self, i: int, name: str, result: CascadeAnswer, *, uncertain: bool) -> None:
        self.results[i][name] = result
        if uncertain and self.questions[name].get("instructions"):
            self.open.setdefault(i, []).append(name)

    def second_questions(self, i: int) -> list[PredicateQuestion]:
        return [
            {"type": "predicate", "name": name, "instructions": self.questions[name].get("instructions", "")}
            for name in self.open[i]
        ]

    def take_second(self, i: int, reply: DecisionResult | RequestError) -> None:
        names = self.open[i]
        if isinstance(reply, RequestError):
            self.second["calls"] += 1
            self.second["inputs"] += 1
            for name in names:
                self._settle(i, name, {"stage": "none", "error": {"code": _TOO_LONG, "message": str(reply)}})
            return
        self._count(self.second, reply, 1)
        for name, answer in zip(names, reply["answers"], strict=True):
            self._settle(i, name, {"stage": "second", "answer": answer})

    def _settle(self, i: int, name: str, result: CascadeAnswer) -> None:
        """Record a second-stage outcome beside the first model's probability.

        An input the second model cannot read gets no answer: the first model's was not certain enough to stand.
        """
        first = self.results[i][name].get("first_probability")
        if first is not None:
            result["first_probability"] = first
        self.results[i][name] = result

    @staticmethod
    def _count(stage: CascadeStage, reply: DecisionBatchResult | DecisionResult, inputs: int) -> None:
        stage["calls"] += 1
        stage["inputs"] += inputs
        stage["input_tokens"] += reply["usage"]["input_tokens"]
        version = reply.get("version")
        if version is not None and version not in stage["versions"]:
            stage["versions"].append(version)

    def outcome(self) -> CascadeResult:
        return {"results": self.results, "first": self.first, "second": self.second}


def cascade_decisions(
    client: SIEClient,
    inputs: Sequence[DecisionInput],
    *,
    questions: Mapping[str, CascadeQuestion],
    first_model: str,
    second_model: str,
    first_lora_adapter: str | None | UnsetLora = LORA_UNSET,
    second_lora_adapter: str | None | UnsetLora = LORA_UNSET,
    max_concurrency: int = 8,
    **options: Any,
) -> CascadeResult:
    """Answer every question about every input, asking the second model only where the first is unsure.

    Args:
        client: The client both stages are called with.
        inputs: ``{"input", "segment"?}`` entries, any number of them.
        questions: The first model's questions by name, each with its routing band and second-stage instructions.
        first_model: A fixed-question decision model.
        second_model: A decision model that reads ``instructions``.
        first_lora_adapter: LoRA of the first model, as for :meth:`SIEClient.decisions`.
        second_lora_adapter: LoRA of the second model.
        max_concurrency: Second-stage calls in flight at once.
        **options: Passed to every call, for example ``gpu`` or ``provision_timeout_s``.

    Raises:
        ValueError: A band or question is malformed, or ``max_concurrency`` is below 1. Nothing was sent.
        SIEError: A call failed for a reason other than its input being too long, as for
            :meth:`SIEClient.decisions`. No partial result is returned.
    """
    cascade = _Cascade(inputs, questions, max_concurrency)
    for positions in cascade.chunks:
        reply = client.decisions(
            first_model,
            inputs=cascade.chunk(positions),
            questions=cascade.first_questions,
            lora_adapter=first_lora_adapter,
            **options,
        )
        cascade.take_first(positions, reply)

    def ask(i: int) -> DecisionResult | RequestError:
        entry = cascade.inputs[i]
        try:
            return client.decisions(
                second_model,
                entry["input"],
                questions=cascade.second_questions(i),
                lora_adapter=second_lora_adapter,
                **options,
            )
        except RequestError as error:
            if error.code != _TOO_LONG:
                raise
            return error

    if cascade.open:
        pool = ThreadPoolExecutor(max_workers=max_concurrency)
        try:
            for i, answer in zip(cascade.open, pool.map(ask, cascade.open), strict=True):
                cascade.take_second(i, answer)
        finally:
            # After a failure, calls that have not started are not sent.
            pool.shutdown(cancel_futures=True)
    return cascade.outcome()


async def cascade_decisions_async(
    client: SIEAsyncClient,
    inputs: Sequence[DecisionInput],
    *,
    questions: Mapping[str, CascadeQuestion],
    first_model: str,
    second_model: str,
    first_lora_adapter: str | None | UnsetLora = LORA_UNSET,
    second_lora_adapter: str | None | UnsetLora = LORA_UNSET,
    max_concurrency: int = 8,
    **options: Any,
) -> CascadeResult:
    """:func:`cascade_decisions` with an async client."""
    cascade = _Cascade(inputs, questions, max_concurrency)
    for positions in cascade.chunks:
        reply = await client.decisions(
            first_model,
            inputs=cascade.chunk(positions),
            questions=cascade.first_questions,
            lora_adapter=first_lora_adapter,
            **options,
        )
        cascade.take_first(positions, reply)
    slots = asyncio.Semaphore(max_concurrency)

    async def ask(i: int) -> DecisionResult | RequestError:
        async with slots:
            try:
                return await client.decisions(
                    second_model,
                    cascade.inputs[i]["input"],
                    questions=cascade.second_questions(i),
                    lora_adapter=second_lora_adapter,
                    **options,
                )
            except RequestError as error:
                if error.code != _TOO_LONG:
                    raise
                return error

    tasks = [asyncio.ensure_future(ask(i)) for i in cascade.open]
    try:
        for i, answer in zip(cascade.open, await asyncio.gather(*tasks), strict=True):
            cascade.take_second(i, answer)
    finally:
        # After a failure or a cancellation, the other calls are stopped.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return cascade.outcome()
