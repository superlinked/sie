"""The generation route accepts exactly the fields listed here.

The route derives its accepted set from ``GenerateRequestModel``. Ingress
therefore follows the request model, so a field added to the model, even for the
document alone, fails this test until the list below is edited on purpose.
"""

from __future__ import annotations

from sie_server.api.generate import _SUPPORTED_FIELDS

_ACCEPTED = {
    "prompt",
    "images",
    "max_new_tokens",
    "temperature",
    "top_p",
    "stop",
    "stream",
    "frequency_penalty",
    "presence_penalty",
    "grammar",
    "seed",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "routing_key",
    "prompt_cache_key",
    "safety_identifier",
    "options",
    "lora_adapter",
}


def test_route_accepts_exactly_the_listed_fields() -> None:
    assert set(_SUPPORTED_FIELDS) == _ACCEPTED
