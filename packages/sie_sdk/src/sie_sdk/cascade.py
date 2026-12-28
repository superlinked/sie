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

The second answer replaces the first. To add the two scores instead, fit limits on earlier inputs with
:func:`fit_second_look` and put them into the question.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from typing_extensions import NotRequired, TypedDict

from sie_sdk.client._lora import LORA_UNSET, UnsetLora
from sie_sdk.client.async_ import SIEAsyncClient
from sie_sdk.client.errors import RequestError, SIEError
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
# A probability this close to 0 or 1 counts as this far from it, so that its log-odds are finite.
_MIN_PROBABILITY = 1e-12


class CombinedScore(TypedDict):
    """How the two models' scores of one question become one verdict, from :func:`fit_second_look`.

    The combined score is each model's log-odds divided by its spread, added up. An input is flagged above ``limit``.
    ``first_limit`` and ``second_limit`` are probabilities, for an input that only one of the models scored.
    """

    first_spread: float
    second_spread: float
    limit: float
    first_limit: float
    second_limit: float


class CascadeQuestion(TypedDict):
    """How one question of the first model is routed.

    A first-stage probability inside ``band`` (both ends included) sends the input to the second model, which reads
    ``instructions``. So does an input the first model finds too long or declines. Without ``instructions`` the
    question is only ever asked of the first model.

    With ``combine``, every scored answer says whether the input is ``flagged``, by both scores where there are two.
    The second model is then asked this question in a request of its own, because some models' answers depend on the
    other questions of a request.
    """

    band: NotRequired[tuple[float, float]]
    instructions: NotRequired[str]
    combine: NotRequired[CombinedScore]


class SecondLook(TypedDict):
    """The part of a :class:`CascadeQuestion` that :func:`fit_second_look` sets."""

    band: tuple[float, float]
    combine: CombinedScore


class CascadeAnswer(TypedDict):
    """The answer to one question about one input.

    ``stage`` is ``"none"`` when neither model could answer: ``error`` then says why and there is no ``answer``.
    ``first_probability`` is what the first model said of an input that went to the second.

    ``second_error`` says why the second model's answer is missing, when ``on_second_error="first"`` let the first
    model's result stand. ``flagged`` and the combined ``score`` belong to a question with ``combine``: ``flagged`` is
    set when at least one model gave a probability, also at stage ``"none"``, and ``score`` when both did.
    """

    stage: Literal["first", "second", "none"]
    answer: NotRequired[DecisionAnswer]
    error: NotRequired[DecisionInputError]
    first_probability: NotRequired[float]
    second_error: NotRequired[DecisionInputError]
    flagged: NotRequired[bool]
    score: NotRequired[float]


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


def _log_odds(probability: float) -> float:
    p = min(max(probability, _MIN_PROBABILITY), 1.0 - _MIN_PROBABILITY)
    return math.log(p) - math.log(1.0 - p)


def _spread(values: Sequence[float]) -> float:
    if min(values) == max(values):
        raise ValueError("a model gives every input the same probability")
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _combined(first: float, second: float, first_spread: float, second_spread: float) -> float:
    return _log_odds(first) / first_spread + _log_odds(second) / second_spread


def fit_second_look(
    first: Sequence[float], second: Sequence[float], *, read_share: float, flag_share: float
) -> SecondLook:
    """Set the limits of one question from both models' probabilities for the same earlier inputs.

    No labels are needed. Collect the probabilities with one question in a call: a model can score a question
    differently beside others, and a question with ``combine`` is asked alone. The limits hold for these weights and
    for inputs like these: fit them again when either changes. Use so many inputs that ``flag_share`` of them is at
    least a few dozen.

    Args:
        first: The first model's probability for each input.
        second: The second model's probability for each input, in the same order.
        read_share: The share of the inputs that the second model reads, those with the highest first probability.
        flag_share: The share of the inputs to flag, below ``read_share``. Leave out the inputs that break the policy,
            and this is the false-alarm rate. For a rare policy it is close to that rate anyway.

    Returns:
        ``band`` and ``combine`` of a :class:`CascadeQuestion`.

    Raises:
        ValueError: The shares, the probabilities or their number cannot give limits.

    Example:
        >>> look = fit_second_look([0.1, 0.2, 0.6, 0.9], [0.2, 0.1, 0.9, 0.7], read_share=0.5, flag_share=0.25)
        >>> look["band"]
        (0.6, 1.0)
        >>> question: CascadeQuestion = {"instructions": "Is the message unsolicited advertising?", **look}
    """
    if not 0.0 < flag_share < read_share < 1.0:
        raise ValueError("the shares must be 0 < flag_share < read_share < 1")
    if len(first) != len(second):
        raise ValueError(f"first has {len(first)} probabilities and second has {len(second)}")
    first, second = [float(p) for p in first], [float(p) for p in second]
    if not all(0.0 <= p <= 1.0 for p in (*first, *second)):
        raise ValueError("every probability must be a number from 0 to 1")
    # 0.29 * 100 is a little less than 29 in floating point.
    read, flag = int(read_share * len(first) + 1e-9), int(flag_share * len(first) + 1e-9)
    read = min(read, len(first) - 1)
    if flag < 1:
        raise ValueError(f"flag_share={flag_share} of {len(first)} inputs is less than one input")
    first_spread, second_spread = _spread([_log_odds(p) for p in first]), _spread([_log_odds(p) for p in second])
    # A score counts only above its limit, so a share is never exceeded, also when inputs have equal scores.
    by_first, by_second = sorted(first, reverse=True), sorted(second, reverse=True)
    read_by_second = [p for p in by_first if p > by_first[read]]
    if len(read_by_second) <= flag:
        raise ValueError("too few inputs, or too many with equal first scores, to read more of them than are flagged")
    low = read_by_second[-1]
    scores = sorted(
        (_combined(a, b, first_spread, second_spread) for a, b in zip(first, second, strict=True) if a >= low),
        reverse=True,
    )
    return {
        "band": (low, 1.0),
        "combine": {
            "first_spread": first_spread,
            "second_spread": second_spread,
            "limit": scores[flag],
            "first_limit": by_first[flag],
            "second_limit": by_second[flag],
        },
    }


def _is_number(value: object) -> bool:
    """Whether a value of a reply is a number, which ``true`` and Python's ``NaN`` in JSON are not."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) < math.inf


def _is_readable(answer: Any) -> bool:
    """Whether an answer has its type, and a predicate its probability."""
    if not isinstance(answer, Mapping) or not isinstance(answer.get("type"), str):
        return False
    return answer["type"] != "predicate" or _is_number(answer.get("probability"))


def _check_combine(name: str, question: CascadeQuestion) -> None:
    combine, band = question.get("combine"), question.get("band")
    if combine is None:
        return
    if band is None:
        raise ValueError(f"{name!r} has combine, so it needs a band")
    numbers: list[Any] = [combine.get(key) for key in CombinedScore.__annotations__]
    if not all(isinstance(number, (int, float)) and math.isfinite(number) for number in numbers):
        raise ValueError(
            f"combine of {name!r} needs a finite number for each of {', '.join(CombinedScore.__annotations__)}"
        )
    if not (combine["first_spread"] > 0 and combine["second_spread"] > 0):
        raise ValueError(f"the spreads of {name!r} must be above 0")
    if not band[0] <= combine["first_limit"] <= band[1]:
        raise ValueError(f"the first_limit of {name!r} must be inside its band")


class _Cascade:
    """Which calls to make and what their answers mean; makes no request itself."""

    def __init__(
        self,
        inputs: Sequence[DecisionInput],
        questions: Mapping[str, CascadeQuestion],
        max_concurrency: int,
        on_second_error: str,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if on_second_error not in ("raise", "first"):
            raise ValueError("on_second_error must be 'raise' or 'first'")
        if not questions:
            raise ValueError("questions must name at least one question of the first model")
        for name, question in questions.items():
            band, instructions = question.get("band"), question.get("instructions")
            if band is not None and not (len(band) == 2 and 0.0 <= band[0] <= band[1] <= 1.0):
                raise ValueError(f"the band of {name!r} must be (low, high) with 0 <= low <= high <= 1")
            if band is not None and not instructions:
                raise ValueError(f"{name!r} has a band, so it needs instructions for the second model")
            _check_combine(name, question)
        self.inputs, self.questions, self.on_second_error = list(inputs), dict(questions), on_second_error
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
                self._judge(name, result, answer, None)
                self._route(i, name, result, uncertain=uncertain)

    def _route(self, i: int, name: str, result: CascadeAnswer, *, uncertain: bool) -> None:
        self.results[i][name] = result
        if uncertain and self.questions[name].get("instructions"):
            self.open.setdefault(i, []).append(name)

    def looks(self) -> list[tuple[int, list[str]]]:
        """The second-stage calls: an input and the questions to ask about it, each one with ``combine`` alone."""
        looks = []
        for i, names in self.open.items():
            together = [name for name in names if self.questions[name].get("combine") is None]
            alone = [[name] for name in names if self.questions[name].get("combine") is not None]
            looks += [(i, group) for group in ([together] if together else []) + alone]
        return looks

    def second_questions(self, names: Sequence[str]) -> list[PredicateQuestion]:
        return [
            {"type": "predicate", "name": name, "instructions": self.questions[name].get("instructions", "")}
            for name in names
        ]

    @staticmethod
    def checked(names: Sequence[str], reply: DecisionResult) -> DecisionResult:
        answers: Any = reply.get("answers")
        usage: Any = reply.get("usage")
        if (
            not isinstance(answers, list)
            or len(answers) != len(names)
            or not all(_is_readable(answer) for answer in answers)
            or not isinstance(usage, Mapping)
            or not _is_number(usage.get("input_tokens"))
        ):
            raise RequestError("unreadable decisions response", "INVALID_RESPONSE", 200)
        return reply

    def keeps(self, error: SIEError) -> bool:
        """Whether a failed second-stage call becomes part of the result instead of being raised.

        ``second_failures`` in ``packages/wire-fixtures/cascade.json`` holds the rule and its cases for both SDKs.
        """
        if isinstance(error, RequestError):
            if error.code == _TOO_LONG:
                return True
            if error.status_code is None:  # The client refused it before sending it.
                return False
        return self.on_second_error == "first"

    def take_second(self, i: int, names: Sequence[str], reply: DecisionResult | SIEError) -> None:
        if isinstance(reply, SIEError):
            self.second["calls"] += 1
            code = getattr(reply, "code", None)
            code = code if isinstance(code, str) and code else type(reply).__name__
            for name in names:
                error: DecisionInputError = {"code": code, "message": str(reply)}
                if self.on_second_error == "first":
                    self.results[i][name]["second_error"] = error
                    continue
                missing: CascadeAnswer = {"stage": "none", "error": error}
                self._judge(name, missing, self.results[i][name].get("answer"), None)
                self._settle(i, name, missing)
            return
        self._count(self.second, reply, 0)
        for name, answer in zip(names, reply["answers"], strict=True):
            result: CascadeAnswer = {"stage": "second", "answer": answer}
            self._judge(name, result, self.results[i][name].get("answer"), answer)
            self._settle(i, name, result)

    def _settle(self, i: int, name: str, result: CascadeAnswer) -> None:
        """Record a second-stage outcome beside the first model's probability.

        An input the second model cannot read gets no answer: the first model's was not certain enough to stand.
        """
        first = self.results[i][name].get("first_probability")
        if first is not None:
            result["first_probability"] = first
        self.results[i][name] = result

    def _judge(
        self, name: str, result: CascadeAnswer, first: DecisionAnswer | None, second: DecisionAnswer | None
    ) -> None:
        """Set ``flagged``, and ``score`` when both models scored the input, for a question with ``combine``."""
        combine = self.questions[name].get("combine")
        if combine is None:
            return
        a = first["probability"] if first is not None and first["type"] == "predicate" else None
        b = second["probability"] if second is not None and second["type"] == "predicate" else None
        if a is not None and b is not None:
            result["score"] = _combined(a, b, combine["first_spread"], combine["second_spread"])
            result["flagged"] = result["score"] > combine["limit"]
        elif a is not None:
            result["flagged"] = a > combine["first_limit"]
        elif b is not None:
            result["flagged"] = b > combine["second_limit"]

    @staticmethod
    def _count(stage: CascadeStage, reply: DecisionBatchResult | DecisionResult, inputs: int) -> None:
        stage["calls"] += 1
        stage["inputs"] += inputs
        stage["input_tokens"] += reply["usage"]["input_tokens"]
        version = reply.get("version")
        if version is not None and version not in stage["versions"]:
            stage["versions"].append(version)

    def outcome(self) -> CascadeResult:
        self.second["inputs"] = len(self.open)
        return {"results": self.results, "first": self.first, "second": self.second}


def _second_call(
    lora_adapter: str | None | UnsetLora, options: Mapping[str, Any], second_options: Mapping[str, Any] | None
) -> dict[str, Any]:
    """The arguments that every second-stage call shares, copied because the caller can change its own."""
    second = dict(second_options or {})
    taken = sorted(second.keys() & {"model", "input", "inputs", "questions", "lora_adapter"})
    if taken:
        raise ValueError(f"second_options cannot set {', '.join(taken)}")
    return {"lora_adapter": lora_adapter, **options, **second}


def cascade_decisions(
    client: SIEClient,
    inputs: Sequence[DecisionInput],
    *,
    questions: Mapping[str, CascadeQuestion],
    first_model: str,
    second_model: str,
    first_lora_adapter: str | None | UnsetLora = LORA_UNSET,
    second_lora_adapter: str | None | UnsetLora = LORA_UNSET,
    second_client: SIEClient | None = None,
    second_options: Mapping[str, Any] | None = None,
    on_second_error: Literal["raise", "first"] = "raise",
    max_concurrency: int = 8,
    **options: Any,
) -> CascadeResult:
    """Answer every question about every input, asking the second model only where the first is unsure.

    Args:
        client: The client both stages are called with, unless ``second_client`` is set.
        inputs: ``{"input", "segment"?}`` entries, any number of them.
        questions: The first model's questions by name, each with its routing band and second-stage instructions.
        first_model: A fixed-question decision model.
        second_model: A decision model that reads ``instructions``.
        first_lora_adapter: LoRA of the first model, as for :meth:`SIEClient.decisions`.
        second_lora_adapter: LoRA of the second model.
        second_client: The client of the second stage, for a second model on another server or with a ``timeout_s`` of
            its own.
        second_options: Options of the second-stage calls, over ``**options``. ``provision_timeout_s`` limits the
            waits and retries of one call, 900 seconds by default.
        on_second_error: What a failed second-stage call does. ``"raise"`` raises it, except that an input too long
            for the second model gets no answer. ``"first"`` keeps the first model's result and puts the reason into
            ``second_error``. A call that the client refuses before sending it is raised either way.
        max_concurrency: Second-stage calls in flight at once.
        **options: Passed to every call, for example ``gpu`` or ``provision_timeout_s``.

    Raises:
        ValueError: A band or question is malformed, ``max_concurrency`` is below 1, ``on_second_error`` is
            unknown, or ``second_options`` sets what the cascade sets itself. Nothing was sent.
        SIEError: A first-stage call failed, as for :meth:`SIEClient.decisions`, or a second-stage call did and
            ``on_second_error`` is ``"raise"``, or the client refused one before sending it. No partial result is
            returned.
    """
    cascade = _Cascade(inputs, questions, max_concurrency, on_second_error)
    second_call = _second_call(second_lora_adapter, options, second_options)
    for positions in cascade.chunks:
        reply = client.decisions(
            first_model,
            inputs=cascade.chunk(positions),
            questions=cascade.first_questions,
            lora_adapter=first_lora_adapter,
            **options,
        )
        cascade.take_first(positions, reply)

    second = second_client or client

    def ask(look: tuple[int, list[str]]) -> DecisionResult | SIEError:
        i, names = look
        try:
            reply = second.decisions(
                second_model, cascade.inputs[i]["input"], questions=cascade.second_questions(names), **second_call
            )
            return cascade.checked(names, reply)
        except SIEError as error:
            if not cascade.keeps(error):
                raise
            return error

    looks = cascade.looks()
    if looks:
        pool = ThreadPoolExecutor(max_workers=max_concurrency)
        try:
            for (i, names), answer in zip(looks, pool.map(ask, looks), strict=True):
                cascade.take_second(i, names, answer)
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
    second_client: SIEAsyncClient | None = None,
    second_options: Mapping[str, Any] | None = None,
    on_second_error: Literal["raise", "first"] = "raise",
    max_concurrency: int = 8,
    **options: Any,
) -> CascadeResult:
    """:func:`cascade_decisions` with an async client."""
    cascade = _Cascade(inputs, questions, max_concurrency, on_second_error)
    second_call = _second_call(second_lora_adapter, options, second_options)
    for positions in cascade.chunks:
        reply = await client.decisions(
            first_model,
            inputs=cascade.chunk(positions),
            questions=cascade.first_questions,
            lora_adapter=first_lora_adapter,
            **options,
        )
        cascade.take_first(positions, reply)
    second = second_client or client
    slots = asyncio.Semaphore(max_concurrency)

    async def ask(i: int, names: list[str]) -> DecisionResult | SIEError:
        async with slots:
            try:
                reply = await second.decisions(
                    second_model, cascade.inputs[i]["input"], questions=cascade.second_questions(names), **second_call
                )
                return cascade.checked(names, reply)
            except SIEError as error:
                if not cascade.keeps(error):
                    raise
                return error

    looks = cascade.looks()
    tasks = [asyncio.ensure_future(ask(i, names)) for i, names in looks]
    try:
        for (i, names), answer in zip(looks, await asyncio.gather(*tasks), strict=True):
            cascade.take_second(i, names, answer)
    finally:
        # After a failure or a cancellation, the other calls are stopped.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return cascade.outcome()
