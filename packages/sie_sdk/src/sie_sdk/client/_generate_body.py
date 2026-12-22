"""The ``/v1/generate`` request body, shared by the sync and async clients."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sie_sdk.client._lora import LORA_UNSET, UnsetLora, merge_lora_extra_body
from sie_sdk.images import ImageLike, convert_images_for_json
from sie_sdk.types import GenerateGrammar, GenerateImage

from ._shared import validate_generate_request_body


def build_generate_body(
    prompt: str,
    *,
    max_new_tokens: int,
    images: Sequence[ImageLike | GenerateImage | dict[str, Any]] | None,
    temperature: float | None,
    top_p: float | None,
    stop: list[str] | None,
    frequency_penalty: float | None,
    presence_penalty: float | None,
    grammar: GenerateGrammar | None,
    seed: int | None,
    logit_bias: dict[str, float] | None,
    routing_key: str | None,
    prompt_cache_key: str | None,
    safety_identifier: str | None,
    lora_adapter: str | None | UnsetLora,
    options: dict[str, Any] | None,
    stream: bool = False,
    logprobs: bool = False,
    top_logprobs: int | None = None,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and validate a generate request body.

    ``grammar`` is the already validated grammar and ``options`` the client's
    resolved options. ``extra_body`` may add members but never conflict with the
    typed LoRA selection, and never replaces the prompt, the token cap or the
    stream flag.
    """
    body: dict[str, Any] = {"prompt": prompt, "max_new_tokens": max_new_tokens}
    if stream:
        body["stream"] = True
    if images is not None:
        body["images"] = convert_images_for_json(images)
    if stop is not None:
        body["stop"] = stop
    optional_fields = {
        "temperature": temperature,
        "top_p": top_p,
        "options": options,
        "frequency_penalty": frequency_penalty,
        "presence_penalty": presence_penalty,
        "grammar": grammar,
        "seed": seed,
        "logit_bias": logit_bias,
        "routing_key": routing_key,
        "prompt_cache_key": prompt_cache_key,
        "safety_identifier": safety_identifier,
    }
    body.update({key: value for key, value in optional_fields.items() if value is not None})
    if lora_adapter is not LORA_UNSET:
        body["lora_adapter"] = lora_adapter
    if logprobs:
        body["logprobs"] = True
        if top_logprobs is not None:
            body["top_logprobs"] = top_logprobs
    body = merge_lora_extra_body(body, extra_body)
    validate_generate_request_body(body)
    if not body.get("logprobs"):
        body.pop("top_logprobs", None)
    body.update(prompt=prompt, max_new_tokens=max_new_tokens)
    if stream:
        body["stream"] = True
    return body
