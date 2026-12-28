"""Unit tests for core.runtime_options.merge_runtime_options.

This is the single merge used by BOTH the single-server HTTP path
(api.options.resolve_runtime_options) and the cluster queue worker
(queue_executor.process_encode_batch). Regression coverage for #1489: the
worker path historically forwarded raw SDK options and dropped profile
``adapter_options.runtime`` defaults (query_template / default_instruction /
pooling / normalize) for every queued request.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from sie_server.adapters._generation_base import GenerationChunk
from sie_server.adapters.fake.adapter import FakeAdapter
from sie_server.config.model import ModelConfig
from sie_server.core import runtime_options
from sie_server.core.encode_pipeline import resolve_encode_output_types
from sie_server.core.runtime_options import (
    GenerationTimeoutError,
    GenerationTimeouts,
    InvalidLoraOptionError,
    apply_generation_runtime_options,
    bound_generation,
    merge_runtime_options,
    merge_runtime_options_with_profile,
    resolve_generation_timeouts,
)
from sie_server.types.inputs import InvalidInputError


def _embedder_config() -> ModelConfig:
    """An instruction-tuned embedder whose prompt lives in profile runtime."""
    return ModelConfig.model_validate(
        {
            "sie_id": "test/instruct-embedder",
            "hf_id": "test/instruct-embedder",
            "inputs": {"text": True},
            "tasks": {"encode": {"dense": {"dim": 8}}},
            "max_sequence_length": 512,
            "profiles": {
                "default": {
                    "max_batch_tokens": 8192,
                    "adapter_path": "sie_server.adapters.sglang.embedding:SGLangEmbeddingAdapter",
                    "adapter_options": {
                        "runtime": {
                            "pooling": "last_token",
                            "normalize": True,
                            "query_template": "Instruct: {instruction}\nQuery: {text}",
                            "default_instruction": "Given a query, retrieve relevant passages",
                        },
                    },
                },
                "alt": {
                    "max_batch_tokens": 8192,
                    "adapter_path": "sie_server.adapters.sglang.embedding:SGLangEmbeddingAdapter",
                    "adapter_options": {"runtime": {"query_template": "alt: {text}"}},
                },
            },
        }
    )


def _lora_config() -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "sie_id": "test/lora-embedder",
            "hf_id": "test/lora-embedder",
            "inputs": {"text": True},
            "tasks": {"encode": {"dense": {"dim": 8}}},
            "profiles": {
                "default": {"max_batch_tokens": 8192, "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter"},
                "banking": {
                    "extends": "default",
                    "adapter_options": {"runtime": {"lora_id": "org/banking-lora"}},
                },
                "served": {
                    "extends": "default",
                    "adapter_options": {"loadtime": {"lora_paths": {"legal": "org/legal-lora"}}},
                },
            },
        }
    )


@pytest.mark.parametrize(
    "request_options",
    [
        {"profile": "banking", "lora_id": "org/banking-lora"},
        {"profile": "banking", "lora": "org/banking-lora"},
        {"profile": "served", "lora_id": "org/legal-lora"},
        {"profile": "served", "lora": "org/legal-lora"},
        {"profile": "served", "lora": "legal"},
        {"profile": "served", "lora_adapter": "legal"},
        {"profile": "banking", "lora_adapter": "org/banking-lora"},
        {"lora": None, "lora_id": None},
    ],
)
def test_a_request_may_select_a_lora_its_profile_declares(request_options: dict[str, Any]) -> None:
    merged, _ = merge_runtime_options_with_profile(_lora_config(), request_options)

    for key in ("lora_adapter", "lora", "lora_id"):
        if key in request_options:
            assert merged["lora"] == ("org/legal-lora" if request_options[key] == "legal" else request_options[key])
    assert "lora_adapter" not in merged
    assert "lora_id" not in merged


@pytest.mark.parametrize(
    "request_options",
    [
        {"lora_id": "attacker/lora"},
        {"lora": "attacker/lora"},
        {"lora_id": "/srv/any/dir"},
        {"profile": "served", "lora_id": "legal"},
        {"profile": "banking", "lora_id": "attacker/lora"},
        {"lora_id": "org/banking-lora"},
        {"profile": "banking", "lora_id": "org/legal-lora"},
        {"profile": "served", "lora": "org/banking-lora"},
        {"profile": "served", "lora_adapter": "attacker/lora"},
    ],
)
def test_a_request_may_not_select_a_lora_its_profile_does_not_declare(request_options: dict[str, Any]) -> None:
    with pytest.raises(runtime_options.UndeclaredLoraError, match="declares"):
        merge_runtime_options_with_profile(_lora_config(), request_options)


def test_the_refusal_does_not_repeat_the_lora_it_was_sent() -> None:
    with pytest.raises(runtime_options.UndeclaredLoraError) as refused:
        merge_runtime_options_with_profile(_lora_config(), {"lora": "attacker/lora"})
    assert "attacker" not in str(refused.value)


@pytest.mark.parametrize("field", ["lora_adapter", "lora", "lora_id"])
def test_explicit_null_overrides_legacy_profile_default(field: str) -> None:
    merged = merge_runtime_options(_lora_config(), {"profile": "banking", field: None})
    assert merged == {"lora": None}
    assert merge_runtime_options(_lora_config(), {"profile": "banking"}) == {"lora": "org/banking-lora"}


def _served_lora_config(runtime: dict[str, Any], *, pinned: bool = False) -> ModelConfig:
    data = _lora_config().model_dump()
    options = data["profiles"]["served"]["adapter_options"]
    options["runtime"] = {"threshold": 0.5, **runtime}
    if pinned:
        options["loadtime"]["lora_paths"]["legal"] = {"id": "org/legal-lora", "revision": "a" * 40}
    return ModelConfig.model_validate(data)


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize(
    ("runtime", "expected"),
    [
        ({"lora": "legal", "lora_id": "org/legal-lora"}, "org/legal-lora"),
        ({"lora_adapter": "legal", "lora_id": "org/legal-lora"}, "org/legal-lora"),
        ({"lora_adapter": "legal", "lora": "org/legal-lora", "lora_id": "org/legal-lora"}, "org/legal-lora"),
        ({"lora": None, "lora_id": "org/legal-lora"}, None),
        ({"lora": "legal", "lora_id": None}, "org/legal-lora"),
        ({"lora_adapter": None, "lora": None, "lora_id": "org/legal-lora"}, None),
        ({"lora_id": "org/legal-lora"}, "org/legal-lora"),
    ],
)
def test_profile_lora_defaults_resolve_served_selection(runtime: dict[str, Any], expected, pinned: bool) -> None:
    config = _served_lora_config(runtime, pinned=pinned)
    before = config.model_dump()

    merged = merge_runtime_options(config, {"profile": "served"})

    assert merged == {"threshold": 0.5, "lora": expected}
    assert config.model_dump() == before
    assert merge_runtime_options(config, None) == {}


@pytest.mark.parametrize("field", ["lora_adapter", "lora", "lora_id"])
@pytest.mark.parametrize("value", [None, "org/legal-lora"])
def test_request_selector_overrides_profile_alias_and_source(field: str, value: str | None) -> None:
    config = _served_lora_config({"lora": "legal", "lora_id": "org/legal-lora"}, pinned=True)
    options = {"profile": "served", field: value, "threshold": 0.75}

    assert merge_runtime_options(config, options) == {"threshold": 0.75, "lora": value}
    assert options == {"profile": "served", field: value, "threshold": 0.75}


@pytest.mark.parametrize(
    "runtime",
    [
        {"lora": "unknown-alias", "lora_id": "org/legal-lora"},
        {"lora": "unknown-alias"},
        {"lora": "org/banking-lora"},
        {"lora": "legal", "lora_id": "org/other"},
        {"lora_adapter": "undeclared"},
        {"lora_adapter": None, "lora": "legal"},
        {"lora_adapter": "legal", "lora": None},
        {"lora": False},
        {"lora_id": []},
    ],
)
def test_invalid_profile_lora_defaults_fail_only_when_selected(runtime: dict[str, Any]) -> None:
    config = _served_lora_config(runtime)
    with pytest.raises(InvalidLoraOptionError):
        merge_runtime_options(config, {"profile": "served"})
    assert merge_runtime_options(config, {"profile": "served", "lora_adapter": None}) == {
        "threshold": 0.5,
        "lora": None,
    }
    assert merge_runtime_options(config, None) == {}


@pytest.mark.parametrize("ref", [None, ""])
def test_profile_lora_default_cannot_resolve_through_an_empty_declaration(ref) -> None:
    data = _served_lora_config({"lora": "legal", "lora_id": "org/legal-lora"}).model_dump()
    data["profiles"]["served"]["adapter_options"]["loadtime"]["lora_paths"]["legal"] = ref
    config = ModelConfig.model_validate(data)
    with pytest.raises(InvalidLoraOptionError, match="declared"):
        merge_runtime_options(config, {"profile": "served"})


@pytest.mark.parametrize("field", [None, "lora_adapter", "lora", "lora_id"])
def test_runtime_selection_cannot_authorize_another_profiles_source(field: str | None) -> None:
    data = _served_lora_config({"lora": "org/banking-lora"}).model_dump()
    data["profiles"]["served"]["adapter_options"]["loadtime"] = {}
    config = ModelConfig.model_validate(data)
    options = {"profile": "served"}
    if field is not None:
        options[field] = "org/banking-lora"
    with pytest.raises(InvalidInputError, match="declar"):
        merge_runtime_options(config, options)
    assert merge_runtime_options(config, {"profile": "served", "lora_adapter": None}) == {
        "threshold": 0.5,
        "lora": None,
    }
    assert merge_runtime_options(config, {"profile": "banking"}) == {"lora": "org/banking-lora"}


def test_request_aliases_still_require_raw_agreement_for_same_declared_source() -> None:
    config = _served_lora_config({"lora": "legal", "lora_id": "org/legal-lora"}, pinned=True)
    with pytest.raises(InvalidLoraOptionError, match="agree"):
        merge_runtime_options(config, {"profile": "served", "lora": "legal", "lora_id": "org/legal-lora"})
    with pytest.raises(runtime_options.UndeclaredLoraError):
        merge_runtime_options(config, {"lora_adapter": "legal"})


@pytest.mark.parametrize(
    "options",
    [
        {"lora": ""},
        {"lora": 42},
        {"lora_id": ["org/banking-lora"]},
        {"lora_adapter": "org/banking-lora", "lora_id": None},
        {"lora": "org/banking-lora", "lora_id": "other"},
    ],
)
def test_invalid_aliases_fail_before_declared_source_admission(options: dict[str, Any]) -> None:
    with pytest.raises(InvalidLoraOptionError):
        merge_runtime_options(_lora_config(), {"profile": "banking", **options})


def test_merges_profile_runtime_under_request_options() -> None:
    """Profile runtime defaults appear even when the request only sends is_query."""
    config = _embedder_config()
    merged = merge_runtime_options(config, {"is_query": True})

    assert merged["query_template"] == "Instruct: {instruction}\nQuery: {text}"
    assert merged["default_instruction"] == "Given a query, retrieve relevant passages"
    assert merged["pooling"] == "last_token"
    assert merged["normalize"] is True
    # Request-supplied key is preserved alongside the merged defaults.
    assert merged["is_query"] is True


def test_request_options_win_over_runtime_defaults() -> None:
    """Per-request overrides take precedence over profile runtime defaults."""
    config = _embedder_config()
    merged = merge_runtime_options(config, {"query_template": "custom: {text}", "normalize": False})

    assert merged["query_template"] == "custom: {text}"
    assert merged["normalize"] is False


def test_none_request_options_yield_profile_defaults() -> None:
    """An empty/None request still receives the profile's runtime defaults."""
    config = _embedder_config()
    merged = merge_runtime_options(config, None)

    assert merged["query_template"] == "Instruct: {instruction}\nQuery: {text}"
    assert merged["default_instruction"] == "Given a query, retrieve relevant passages"


def test_profile_key_selects_profile_and_is_consumed() -> None:
    """The 'profile' key chooses the profile and is not forwarded to the adapter."""
    config = _embedder_config()
    merged = merge_runtime_options(config, {"profile": "alt", "is_query": True})

    assert merged["query_template"] == "alt: {text}"
    assert "profile" not in merged
    assert merged["is_query"] is True


def test_merge_returns_the_selected_profile_with_options() -> None:
    config = _embedder_config()

    merged, selected_profile = merge_runtime_options_with_profile(config, {"profile": "alt"})

    assert merged["query_template"] == "alt: {text}"
    assert selected_profile.runtime["query_template"] == "alt: {text}"


def test_encode_output_type_lists_are_independent() -> None:
    config = _embedder_config()
    effective_options, selected_profile = merge_runtime_options_with_profile(config, None)

    adapter_output_types, response_output_types = resolve_encode_output_types(
        config,
        ["dense"],
        selected_profile,
        effective_options,
    )
    adapter_output_types.append("sparse")

    assert response_output_types == ["dense"]


def test_profile_output_types_restrict_model_wide_capabilities() -> None:
    config = ModelConfig.model_validate(
        {
            "sie_id": "test/multi-output",
            "hf_id": "test/multi-output",
            "inputs": {"text": True},
            "tasks": {"encode": {"dense": {"dim": 8}, "sparse": {"dim": 32}}},
            "max_sequence_length": 512,
            "profiles": {
                "default": {
                    "max_batch_tokens": 8192,
                    "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter",
                    "adapter_options": {"runtime": {"output_types": ["sparse"]}},
                },
            },
        }
    )
    effective_options, selected_profile = merge_runtime_options_with_profile(
        config,
        {"output_types": ["dense"]},
    )

    with pytest.raises(InvalidInputError, match="does not support output types"):
        resolve_encode_output_types(
            config,
            ["dense"],
            selected_profile,
            effective_options,
        )


def test_unknown_profile_raises_invalid_input() -> None:
    """An unknown caller-selected profile is classified as invalid input."""
    config = _embedder_config()
    with pytest.raises(InvalidInputError, match="nope"):
        merge_runtime_options(config, {"profile": "nope"})


@pytest.mark.parametrize("profile", ["", " ", [], {}, 0, False, ["alt"], {"name": "alt"}])
def test_malformed_profile_selector_raises_invalid_input(profile: object) -> None:
    config = _embedder_config()

    with pytest.raises(InvalidInputError, match=r"options\.profile"):
        merge_runtime_options(config, {"profile": profile})


@pytest.mark.parametrize("policy", [[], ["truncate_text"], {}, {"a": 1}, 0, True, "drop", ""])
def test_invalid_overflow_policy_raises_invalid_input_on_both_ingress_paths(policy: object) -> None:
    """The queue worker merges options here too, so an invalid policy is a 400, not an inference error."""
    config = _embedder_config()

    with pytest.raises(InvalidInputError, match="Invalid overflow_policy"):
        merge_runtime_options(config, {"overflow_policy": policy})


@pytest.mark.parametrize("policy", ["default", "truncate_text", "error", None])
def test_valid_overflow_policies_pass_through(policy: str | None) -> None:
    merged = merge_runtime_options(_embedder_config(), {"overflow_policy": policy})
    assert merged["overflow_policy"] == policy


def _generation_config() -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "sie_id": "test/generator",
            "hf_id": "test/generator",
            "inputs": {"text": True},
            "tasks": {"generate": {"context_length": 4096, "max_output_tokens": 512}},
            "max_sequence_length": 4096,
            "profiles": {
                "default": {
                    "max_batch_tokens": 4096,
                    "kv_budget_tokens": 2048,
                    "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter",
                    "adapter_options": {
                        "runtime": {
                            "default_sampling": {"temperature": 0.7, "top_p": 0.8},
                            "stop_tokens": ["</s>"],
                            "overall_timeout_s": 60,
                        }
                    },
                }
            },
        }
    )


def test_generation_runtime_defaults_apply_below_typed_fields() -> None:
    resolved = apply_generation_runtime_options(
        _generation_config(),
        {"profile": "default"},
        {"prompt": "hi", "temperature": 1.0, "stop": ["DONE"]},
    )

    assert resolved["temperature"] == 1.0
    assert resolved["top_p"] == 0.8
    assert resolved["stop"] == ["DONE", "</s>"]
    assert "profile" not in resolved


def test_generation_request_runtime_overrides_profile_defaults() -> None:
    resolved = apply_generation_runtime_options(
        _generation_config(),
        {"default_sampling": {"temperature": 0.2}},
        {"prompt": "hi"},
    )

    assert resolved["temperature"] == 0.2
    assert resolved["top_p"] == 0.8


def test_generation_frequency_penalty_and_seed_defaults_apply() -> None:
    config = _generation_config()
    config.profiles["default"].adapter_options.runtime["default_sampling"] |= {
        "frequency_penalty": 0.5,
        "seed": -(1 << 63),
    }

    resolved = apply_generation_runtime_options(config, None, {"prompt": "hi"})

    assert resolved["frequency_penalty"] == 0.5
    assert resolved["seed"] == -(1 << 63)


_CHAT_RECIPE = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
_JSON_GRAMMAR = {"json_schema": {"type": "object", "properties": {"injured": {"type": "integer"}}}}


def _chat_recipe_config() -> ModelConfig:
    config = _generation_config()
    config.profiles["default"].adapter_options.runtime["default_sampling"] = dict(_CHAT_RECIPE)
    return config


@pytest.mark.parametrize("grammar", [_JSON_GRAMMAR, {"regex": "(yes|no)"}])
def test_generation_grammar_request_defaults_to_greedy_without_penalties(grammar: dict[str, Any]) -> None:
    resolved = apply_generation_runtime_options(
        _chat_recipe_config(),
        None,
        {"prompt": "hi", "max_new_tokens": 64, "grammar": grammar},
    )

    assert resolved["temperature"] == 0.0
    assert resolved["presence_penalty"] == 0.0
    assert resolved["frequency_penalty"] == 0.0
    # Inert at temperature 0; kept as the profile sets them.
    assert resolved["top_p"] == 0.8
    assert resolved["top_k"] == 20
    assert resolved["grammar"] == grammar


def test_generation_grammar_request_keeps_explicit_sampler_fields() -> None:
    resolved = apply_generation_runtime_options(
        _chat_recipe_config(),
        None,
        {
            "prompt": "hi",
            "max_new_tokens": 64,
            "grammar": _JSON_GRAMMAR,
            "temperature": 0.9,
            "presence_penalty": 0.4,
        },
    )

    assert resolved["temperature"] == 0.9
    assert resolved["presence_penalty"] == 0.4
    assert resolved["frequency_penalty"] == 0.0


def test_generation_grammar_request_keeps_request_default_sampling() -> None:
    resolved = apply_generation_runtime_options(
        _chat_recipe_config(),
        {"default_sampling": {"temperature": 0.3, "presence_penalty": 1.0}},
        {"prompt": "hi", "max_new_tokens": 64, "grammar": _JSON_GRAMMAR},
    )

    assert resolved["temperature"] == 0.3
    assert resolved["presence_penalty"] == 1.0
    assert resolved["top_p"] == 0.8


def test_generation_grammar_request_without_profile_sampling_is_greedy() -> None:
    config = _generation_config()
    del config.profiles["default"].adapter_options.runtime["default_sampling"]

    resolved = apply_generation_runtime_options(
        config,
        None,
        {"prompt": "hi", "max_new_tokens": 64, "grammar": _JSON_GRAMMAR},
    )

    assert resolved["temperature"] == 0.0
    assert resolved["presence_penalty"] == 0.0
    assert "top_p" not in resolved


@pytest.mark.parametrize("grammar", [None, "absent"])
def test_generation_unconstrained_request_keeps_profile_recipe(grammar: object) -> None:
    params: dict[str, Any] = {"prompt": "hi", "max_new_tokens": 64}
    if grammar != "absent":
        params["grammar"] = grammar

    resolved = apply_generation_runtime_options(_chat_recipe_config(), None, params)

    assert resolved["temperature"] == 0.7
    assert resolved["top_p"] == 0.8
    assert resolved["top_k"] == 20
    assert resolved["presence_penalty"] == 1.5
    assert resolved.get("frequency_penalty") is None


def test_generation_profile_default_min_new_tokens_caps_to_explicit_max() -> None:
    config = _generation_config()
    config.profiles["default"].adapter_options.runtime["default_sampling"]["min_new_tokens"] = 10

    resolved = apply_generation_runtime_options(
        config,
        None,
        {"prompt": "hi", "max_new_tokens": 1},
    )

    assert resolved["max_new_tokens"] == 1
    assert resolved["min_tokens"] == 1


def test_generation_request_sampling_min_new_tokens_above_max_fails() -> None:
    with pytest.raises(
        ValueError,
        match=r"options\.default_sampling\.min_new_tokens.*must not exceed max_new_tokens",
    ):
        apply_generation_runtime_options(
            _generation_config(),
            {"default_sampling": {"min_new_tokens": 10}},
            {"prompt": "hi", "max_new_tokens": 1},
        )


def test_generation_explicit_min_tokens_above_max_fails() -> None:
    config = _generation_config()
    del config.profiles["default"].adapter_options.runtime["default_sampling"]

    with pytest.raises(
        ValueError,
        match=r"min_tokens \(10\) must not exceed max_new_tokens \(1\)",
    ):
        apply_generation_runtime_options(
            config,
            None,
            {"prompt": "hi", "max_new_tokens": 1, "min_tokens": 10},
        )


def test_generation_non_default_profile_requires_model_variant_identity() -> None:
    with pytest.raises(ValueError, match="model:profile"):
        apply_generation_runtime_options(
            _generation_config(),
            {"profile": "fast"},
            {"prompt": "hi"},
        )


def test_generation_unknown_option_fails_closed() -> None:
    with pytest.raises(ValueError, match="unsupported generation option"):
        apply_generation_runtime_options(
            _generation_config(),
            {"not_executable": True},
            {"prompt": "hi"},
        )


@pytest.mark.parametrize(
    "sampling",
    [
        {"temperature": "0.7"},
        {"top_p": None},
        {"presence_penalty": float("inf")},
        {"temperature": 1 << 1024},
        {"top_k": 1 << 1024},
        {"min_new_tokens": 1 << 1024},
        {"frequency_penalty": -2.1},
        {"top_k": True},
        {"min_new_tokens": -1},
        {"seed": True},
        {"seed": 1 << 63},
        {"seed": 1 << 1024},
    ],
)
def test_generation_invalid_sampling_option_fails_closed(sampling: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="invalid value"):
        apply_generation_runtime_options(
            _generation_config(),
            {"default_sampling": sampling},
            {"prompt": "hi"},
        )


@pytest.mark.parametrize("value", [float("inf"), 1 << 1024])
def test_generation_non_finite_timeout_fails_closed(value: float) -> None:
    with pytest.raises(ValueError, match="positive number"):
        apply_generation_runtime_options(_generation_config(), {"overall_timeout_s": value}, {"prompt": "hi"})


@pytest.mark.parametrize("key", ["first_chunk_timeout_s", "inter_chunk_timeout_s", "overall_timeout_s"])
@pytest.mark.parametrize("value", [1e300, 2.0**64, 1 << 64])
def test_generation_request_timeout_beyond_duration_range_fails_closed(key: str, value: float) -> None:
    with pytest.raises(ValueError, match=r"less than 2\^64 seconds"):
        apply_generation_runtime_options(_generation_config(), {key: value}, {"prompt": "hi"})


def test_generation_request_timeout_below_duration_range_is_accepted() -> None:
    largest_below = float.fromhex("0x1.fffffffffffffp+63")
    apply_generation_runtime_options(_generation_config(), {"overall_timeout_s": largest_below}, {"prompt": "hi"})


def test_generation_timeouts_resolve_from_profile_and_request() -> None:
    config = _generation_config()

    assert resolve_generation_timeouts(config, None) == GenerationTimeouts(first_chunk_s=None, overall_s=60.0)
    assert resolve_generation_timeouts(
        config,
        {"first_chunk_timeout_s": 5, "overall_timeout_s": 12.5},
    ) == GenerationTimeouts(first_chunk_s=5.0, overall_s=12.5)

    undeclared = _generation_config()
    del undeclared.profiles["default"].adapter_options.runtime["overall_timeout_s"]
    assert resolve_generation_timeouts(undeclared, None) == GenerationTimeouts()


class _Engine:
    def __init__(self, delays: list[float]) -> None:
        self.delays = delays
        self.closed = False

    async def chunks(self) -> AsyncIterator[int]:
        try:
            for index, delay in enumerate(self.delays):
                await asyncio.sleep(delay)
                yield index
        finally:
            self.closed = True


async def _drain(chunks: AsyncIterator[int]) -> list[int]:
    return [chunk async for chunk in chunks]


async def test_bound_generation_passes_chunks_through_within_timeouts() -> None:
    engine = _Engine([0.0, 0.0, 0.0])

    chunks = await _drain(bound_generation(engine.chunks(), GenerationTimeouts(first_chunk_s=1.0, overall_s=1.0)))

    assert chunks == [0, 1, 2]
    assert engine.closed


async def test_bound_generation_without_timeouts_is_unbounded() -> None:
    engine = _Engine([0.05, 0.05])

    assert await _drain(bound_generation(engine.chunks(), GenerationTimeouts())) == [0, 1]


async def test_bound_generation_first_chunk_timeout_aborts_the_engine() -> None:
    engine = _Engine([5.0])

    with pytest.raises(GenerationTimeoutError) as raised:
        await _drain(bound_generation(engine.chunks(), GenerationTimeouts(first_chunk_s=0.05, overall_s=5.0)))

    assert raised.value.code == "first_chunk_timeout"
    assert engine.closed


async def test_bound_generation_overall_timeout_applies_after_the_first_chunk() -> None:
    engine = _Engine([0.0, 0.0, 5.0])

    with pytest.raises(GenerationTimeoutError) as raised:
        await _drain(bound_generation(engine.chunks(), GenerationTimeouts(first_chunk_s=0.05, overall_s=0.2)))

    assert raised.value.code == "overall_timeout"
    assert engine.closed


class _EngineWithHangingAbort:
    def __init__(self) -> None:
        self.close_started = False

    def __aiter__(self) -> _EngineWithHangingAbort:
        return self

    async def __anext__(self) -> int:
        await asyncio.sleep(10)
        return 0

    async def aclose(self) -> None:
        self.close_started = True
        await asyncio.sleep(10)


async def test_bound_generation_does_not_wait_on_a_hung_engine_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_options, "_GENERATION_CLOSE_TIMEOUT_S", 0.05)
    engine = _EngineWithHangingAbort()
    loop = asyncio.get_running_loop()
    started = loop.time()

    with pytest.raises(GenerationTimeoutError) as raised:
        await _drain(bound_generation(engine, GenerationTimeouts(first_chunk_s=0.05)))

    assert raised.value.code == "first_chunk_timeout"
    assert engine.close_started
    assert loop.time() - started < 2.0


class _AdapterWithHangingAbort(FakeAdapter):
    """A generation engine whose abort on cancellation takes a while."""

    def __init__(self, abort_s: float) -> None:
        super().__init__()
        self.abort_s = abort_s
        self.abort_started = False
        self.abort_finished = False

    async def generate(self, prompt: str, **kwargs: Any) -> AsyncIterator[GenerationChunk]:
        _ = (prompt, kwargs)
        try:
            await asyncio.sleep(30)
            yield GenerationChunk(text_delta="late")
        except asyncio.CancelledError:
            self.abort_started = True
            await asyncio.sleep(self.abort_s)
            self.abort_finished = True
            raise


async def test_bound_generation_answers_before_a_slow_engine_abort_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime_options, "_GENERATION_CLOSE_TIMEOUT_S", 0.1)
    adapter = _AdapterWithHangingAbort(abort_s=0.5)
    adapter.load("cpu")
    chunks = adapter.generate_with_preflight({"prompt": "hi", "max_new_tokens": 4}, None)
    loop = asyncio.get_running_loop()
    started = loop.time()

    with pytest.raises(GenerationTimeoutError) as raised:
        await _drain(bound_generation(chunks, GenerationTimeouts(first_chunk_s=0.05)))

    elapsed = loop.time() - started
    assert raised.value.code == "first_chunk_timeout"
    assert elapsed < 0.4, elapsed
    assert adapter.abort_started
    assert not adapter.abort_finished

    await asyncio.sleep(0.6)
    assert adapter.abort_finished, "the engine abort must be allowed to finish in the background"


async def test_bound_generation_keeps_engine_timeout_errors() -> None:
    async def failing() -> AsyncIterator[int]:
        raise TimeoutError("engine read timed out")
        yield 0

    with pytest.raises(TimeoutError) as raised:
        await _drain(bound_generation(failing(), GenerationTimeouts(overall_s=5.0)))

    assert not isinstance(raised.value, GenerationTimeoutError)


def _late_interaction_config() -> ModelConfig:
    """A multivector model whose profiles expose MUVERA (dense) and SMVE (sparse) outputs."""
    return ModelConfig.model_validate(
        {
            "sie_id": "test/late-interaction",
            "hf_id": "test/late-interaction",
            "inputs": {"text": True},
            "tasks": {"encode": {"dense": None, "sparse": None, "multivector": {"dim": 8}}},
            "max_sequence_length": 512,
            "profiles": {
                "default": {
                    "max_batch_tokens": 8192,
                    "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter",
                    "adapter_options": {"runtime": {"output_types": ["multivector"]}},
                },
                "smve": {
                    "extends": "default",
                    "adapter_options": {"runtime": {"output_types": ["sparse"], "smve": {}}},
                },
                "muvera_and_smve": {
                    "extends": "default",
                    "adapter_options": {
                        "runtime": {"output_types": ["dense", "sparse", "multivector"], "muvera": {}, "smve": {}}
                    },
                },
            },
        }
    )


def test_smve_profile_asks_the_adapter_for_multivectors() -> None:
    config = _late_interaction_config()
    effective_options, selected_profile = merge_runtime_options_with_profile(config, {"profile": "smve"})

    adapter_output_types, response_output_types = resolve_encode_output_types(
        config, None, selected_profile, effective_options
    )

    assert adapter_output_types == ["multivector"]
    assert response_output_types == ["sparse"]


def test_muvera_and_smve_share_one_multivector_request() -> None:
    config = _late_interaction_config()
    effective_options, selected_profile = merge_runtime_options_with_profile(config, {"profile": "muvera_and_smve"})

    adapter_output_types, response_output_types = resolve_encode_output_types(
        config, ["dense", "sparse", "multivector"], selected_profile, effective_options
    )

    assert adapter_output_types == ["multivector"]
    assert response_output_types == ["dense", "sparse", "multivector"]


def test_sparse_without_smve_still_comes_from_the_adapter() -> None:
    config = ModelConfig.model_validate(
        {
            "sie_id": "test/sparse",
            "hf_id": "test/sparse",
            "inputs": {"text": True},
            "tasks": {"encode": {"sparse": {"dim": 32}}},
            "max_sequence_length": 512,
            "profiles": {
                "default": {
                    "max_batch_tokens": 8192,
                    "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter",
                    "adapter_options": {"runtime": {"output_types": ["sparse"]}},
                },
            },
        }
    )
    effective_options, selected_profile = merge_runtime_options_with_profile(config, None)

    adapter_output_types, _ = resolve_encode_output_types(config, ["sparse"], selected_profile, effective_options)

    assert adapter_output_types == ["sparse"]
