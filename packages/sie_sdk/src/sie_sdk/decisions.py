"""Request body and response checks of ``SIEClient.decisions`` (``POST /v1/decisions``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sie_sdk.client._lora import LORA_UNSET, UnsetLora, lora_selection
from sie_sdk.client.errors import RequestError
from sie_sdk.types import RequestMetadata


def build_decisions_body(
    model: str,
    input: str | Sequence[Mapping[str, Any]] | None,
    *,
    inputs: Sequence[Mapping[str, Any]] | None = None,
    questions: Sequence[Mapping[str, Any]] | None = None,
    segment: str | None = None,
    lora_adapter: str | None | UnsetLora = LORA_UNSET,
    safety_identifier: str | None = None,
) -> dict[str, Any]:
    """The JSON body of a decisions call. The server checks the questions.

    Raises:
        RequestError: Not exactly one of ``input`` and ``inputs`` was given.
    """
    if (input is None) == (inputs is None):
        raise RequestError("pass exactly one of input and inputs", code="INVALID_INPUT", param="input")
    body: dict[str, Any] = {"model": model}
    if inputs is None:
        body["input"] = input if isinstance(input, str) else list(input or ())
    else:
        body["inputs"] = [dict(entry) for entry in inputs]
    if segment is not None:
        body["segment"] = segment
    if questions is not None:
        body["questions"] = [dict(question) for question in questions]
    if safety_identifier is not None:
        body["safety_identifier"] = safety_identifier
    if lora_adapter is not LORA_UNSET:
        lora_selection({"lora_adapter": lora_adapter})
        body["lora_adapter"] = lora_adapter
    return body


def check_decisions_response(
    data: Mapping[str, Any],
    body: Mapping[str, Any],
    *,
    request: RequestMetadata | None = None,
) -> None:
    """Refuse a 200 that does not answer the request position by position.

    Raises:
        RequestError: ``answers`` or ``results`` is missing or malformed, or
            ``results`` does not hold one entry per input.
    """
    if "inputs" not in body:
        problem = None if isinstance(data.get("answers"), list) else "no answers list"
    else:
        results, expected = data.get("results"), len(body["inputs"])
        if not isinstance(results, list):
            problem = "no results list"
        elif len(results) != expected:
            problem = f"{len(results)} results for {expected} inputs"
        elif not all(
            isinstance(entry, Mapping)
            and (isinstance(entry.get("answers"), list) or isinstance(entry.get("error"), Mapping))
            for entry in results
        ):
            problem = "a result with neither answers nor an error"
        else:
            problem = None
    if problem is not None:
        raise RequestError(
            f"unreadable decisions response: {problem}", code="INVALID_RESPONSE", status_code=200, request=request
        )
