from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest
from sie_server.adapters._generation_base import (
    REASONING_CONTROL_TOKENS,
    GenerationChunk,
    GenerationError,
    GenerationInputTooLongError,
    GenerationInvalidRequestError,
    GenerationUnsupportedFieldError,
    ToolCallDelta,
    apply_visible_stop,
    client_safe_generation_error_code,
    client_safe_generation_error_message,
    client_safe_generation_error_param,
    collect_generation,
    reasoning_expected_after_prompt,
    reasoning_starts_in_prompt,
    resolve_reasoning_format,
    suppress_thinking_blocks,
)

_GEMMA_OPEN = "<" + "|channel" + ">" + "thought\n"
_GEMMA_CLOSE = "<" + "channel|" + ">"
_GEMMA_THINK = "<" + "|think|" + ">"
_GEMMA_TURN = "<" + "|turn" + ">"
_GEMMA_END = "<" + "turn|" + ">"


class _FutureUnsupportedFieldError(GenerationUnsupportedFieldError):
    pass


@pytest.mark.parametrize(
    ("code", "message", "expected"),
    [
        ("inference_error", "SENSITIVE_RUNTIME", "internal error during generation"),
        ("MODEL_OUTPUT_PARSE_ERROR", "invalid model JSON", "invalid model JSON"),
        ("future_adapter_error", "SENSITIVE_FUTURE_DETAIL", "generation terminated with an upstream error"),
    ],
)
def test_client_safe_generation_error_message_is_allowlisted(
    code: str,
    message: str,
    expected: str,
) -> None:
    assert client_safe_generation_error_message(code, message) == expected


def test_client_safe_generation_error_code_is_closed() -> None:
    for code in [
        "inference_error",
        "grammar_compile_failed",
        "INPUT_TOO_LONG",
        "MODEL_LOADING",
        "MODEL_OUTPUT_PARSE_ERROR",
        "RESOURCE_EXHAUSTED",
        "COLD_START_RATE_LIMITED",
        "LORA_LOADING",
        "PAYLOAD_TOO_LARGE",
        "cancelled",
        "context_exceeded",
        "empty_model_output",
        "grammar_invalid",
        "invalid_request",
        "parallel_tool_calls_violated",
        "rate_limit_exceeded",
        "tool_call_parse_error",
        "transport_failure",
        "unsupported_field",
    ]:
        assert client_safe_generation_error_code(code) == code
    assert client_safe_generation_error_code("SENSITIVE_ADAPTER_ERROR_CODE_SENTINEL") == "inference_error"


def test_client_safe_generation_error_param_is_subtype_and_value_bounded() -> None:
    internal = GenerationError("internal")
    internal.param = "n"

    assert client_safe_generation_error_param(internal) is None
    assert client_safe_generation_error_param(_FutureUnsupportedFieldError("n")) is None
    assert client_safe_generation_error_param(GenerationUnsupportedFieldError("SENSITIVE_FIELD")) is None
    assert client_safe_generation_error_param(GenerationUnsupportedFieldError("top_k")) == "top_k"
    assert client_safe_generation_error_param(GenerationUnsupportedFieldError("n")) == "n"
    assert client_safe_generation_error_param(GenerationUnsupportedFieldError("best_of")) == "best_of"
    assert client_safe_generation_error_param(GenerationInvalidRequestError("SENSITIVE_FIELD", "bad")) is None
    assert client_safe_generation_error_param(GenerationInvalidRequestError("top_logprobs", "bad")) == "top_logprobs"
    assert client_safe_generation_error_param(GenerationInputTooLongError("too long")) == "prompt"
    assert client_safe_generation_error_param(GenerationUnsupportedFieldError("lora_path")) == "lora_adapter"
    assert client_safe_generation_error_param(GenerationInvalidRequestError("lora_path", "bad")) == "lora_adapter"
    assert (
        client_safe_generation_error_param(GenerationInputTooLongError("too long", param="lora_path")) == "lora_adapter"
    )


async def _chunks(*chunks: GenerationChunk) -> AsyncIterator[GenerationChunk]:
    for chunk in chunks:
        yield chunk


class _FailingCloseSource:
    def __init__(self, chunks: list[GenerationChunk]) -> None:
        self._chunks = chunks
        self._index = 0
        self.close_calls = 0

    def __aiter__(self) -> _FailingCloseSource:
        return self

    async def __anext__(self) -> GenerationChunk:
        if self._index >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    async def aclose(self) -> None:
        self.close_calls += 1
        raise RuntimeError("cleanup failed")


class _CloseTrackingSource:
    def __init__(self, chunks: list[GenerationChunk], *, error: BaseException | None = None) -> None:
        self._chunks = chunks
        self._index = 0
        self._error = error
        self.close_calls = 0
        self.next_started = asyncio.Event()

    def __aiter__(self) -> _CloseTrackingSource:
        return self

    async def __anext__(self) -> GenerationChunk:
        self.next_started.set()
        if self._index < len(self._chunks):
            chunk = self._chunks[self._index]
            self._index += 1
            return chunk
        if self._error is not None:
            raise self._error
        await asyncio.Event().wait()
        raise AssertionError("unreachable")  # pragma: no cover

    async def aclose(self) -> None:
        self.close_calls += 1


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_handles_delimiters_split_across_chunks() -> None:
    raw = "<think>private chain of thought</think>Visible answer"
    source = _chunks(
        *(GenerationChunk(text_delta=char, is_first=index == 0) for index, char in enumerate(raw)),
        GenerationChunk(
            text_delta="",
            done=True,
            finish_reason="stop",
            prompt_tokens=3,
            completion_tokens=11,
        ),
    )

    normalized = [chunk async for chunk in suppress_thinking_blocks(source)]

    assert "".join(chunk.text_delta for chunk in normalized) == "Visible answer"
    assert sum(chunk.is_first for chunk in normalized) == 1
    first_visible = next(chunk for chunk in normalized if chunk.text_delta)
    assert first_visible.is_first is True
    terminal = normalized[-1]
    assert terminal.done is True
    assert terminal.finish_reason == "stop"
    assert terminal.prompt_tokens == 3
    assert terminal.completion_tokens == 11


@pytest.mark.asyncio
async def test_suppress_gemma_thinking_handles_boundaries_split_across_chunks() -> None:
    raw = _GEMMA_OPEN + "private chain of thought" + _GEMMA_CLOSE + "Visible answer"
    source = _chunks(
        *(GenerationChunk(text_delta=char, is_first=index == 0) for index, char in enumerate(raw)),
        GenerationChunk(
            text_delta="",
            done=True,
            finish_reason="stop",
            prompt_tokens=5,
            completion_tokens=13,
        ),
    )

    normalized = [chunk async for chunk in suppress_thinking_blocks(source, reasoning_format="gemma4")]

    assert "".join(chunk.text_delta for chunk in normalized) == "Visible answer"
    assert sum(chunk.is_first for chunk in normalized) == 1
    terminal = normalized[-1]
    assert terminal.done is True
    assert terminal.finish_reason == "stop"
    assert terminal.prompt_tokens == 5
    assert terminal.completion_tokens == 13


@pytest.mark.asyncio
async def test_suppress_gemma_thinking_can_start_inside_prompt_seeded_reasoning() -> None:
    prompt = "prefix" + _GEMMA_OPEN.removesuffix("thought\n")
    source = _chunks(
        GenerationChunk(text_delta="thought\nprivate reasoning" + _GEMMA_CLOSE[:5], is_first=True),
        GenerationChunk(text_delta=_GEMMA_CLOSE[5:] + "Visible answer"),
        GenerationChunk(text_delta="", done=True, finish_reason="stop"),
    )

    normalized = [
        chunk
        async for chunk in suppress_thinking_blocks(
            source,
            start_inside=reasoning_starts_in_prompt(prompt, "gemma4"),
            reasoning_format="gemma4",
        )
    ]

    assert "".join(chunk.text_delta for chunk in normalized) == "Visible answer"


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_can_start_inside_prompt_seeded_reasoning() -> None:
    source = _chunks(
        GenerationChunk(text_delta="private reasoning</thi", is_first=True),
        GenerationChunk(text_delta="nk>Visible answer"),
        GenerationChunk(text_delta="", done=True, finish_reason="stop"),
    )

    normalized = [chunk async for chunk in suppress_thinking_blocks(source, start_inside=True)]

    assert "".join(chunk.text_delta for chunk in normalized) == "Visible answer"


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_preserves_normal_text_and_logprobs() -> None:
    logprobs = (
        {
            "token": "hello",
            "logprob": -0.1,
            "bytes": list(b"hello"),
            "top_logprobs": [],
        },
    )
    ordinary = GenerationChunk(text_delta="hello", is_first=True, logprobs=logprobs)
    terminal = GenerationChunk(text_delta="", done=True, finish_reason="stop")

    normalized = [chunk async for chunk in suppress_thinking_blocks(_chunks(ordinary, terminal))]

    assert normalized == [ordinary, terminal]


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["answer <", "answer </", "answer <thi"])
async def test_suppress_thinking_blocks_flushes_partial_marker_prefix_at_end(text: str) -> None:
    source = _chunks(
        GenerationChunk(text_delta=text, is_first=True),
        GenerationChunk(text_delta="", done=True, finish_reason="stop"),
    )

    normalized = [chunk async for chunk in suppress_thinking_blocks(source)]

    assert "".join(chunk.text_delta for chunk in normalized) == text
    assert normalized[-1].done is True


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_hides_truncated_reasoning_and_its_logprobs() -> None:
    reasoning_logprobs = (
        {
            "token": "private",
            "logprob": -0.1,
            "bytes": list(b"private"),
            "top_logprobs": [],
        },
    )
    source = _chunks(
        GenerationChunk(text_delta="<think>private", is_first=True, logprobs=reasoning_logprobs),
        GenerationChunk(
            text_delta="",
            done=True,
            finish_reason="length",
            completion_tokens=2,
            logprobs=reasoning_logprobs,
        ),
    )

    normalized = [chunk async for chunk in suppress_thinking_blocks(source)]

    assert len(normalized) == 2
    assert normalized[0].done is False
    assert normalized[0].text_delta == ""
    assert normalized[0].is_first is False
    assert normalized[0].logprobs is None
    assert normalized[1].done is True
    assert normalized[1].finish_reason == "length"
    assert normalized[1].error_code is None
    assert normalized[1].completion_tokens == 2
    assert normalized[1].text_delta == ""
    assert normalized[1].logprobs is None


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_normalizes_non_streaming_candidates() -> None:
    candidate_logprobs = [{"token": "<think>", "logprob": -0.2}]
    terminal = GenerationChunk(
        text_delta="",
        done=True,
        finish_reason="stop",
        candidates=(
            {
                "text": "<think>secret</think>answer one",
                "finish_reason": "stop",
                "logprobs": candidate_logprobs,
            },
            {
                "text": "answer two",
                "finish_reason": "stop",
                "logprobs": None,
            },
            {
                "text": "answer <thi",
                "finish_reason": "stop",
                "logprobs": [{"token": "<thi", "logprob": -0.3}],
            },
        ),
    )

    [normalized] = [chunk async for chunk in suppress_thinking_blocks(_chunks(terminal))]

    assert normalized.candidates is not None
    assert normalized.candidates[0]["text"] == "answer one"
    assert normalized.candidates[0]["logprobs"] is None
    assert normalized.candidates[1]["text"] == "answer two"
    assert normalized.candidates[2]["text"] == "answer <thi"
    assert normalized.candidates[2]["logprobs"] == [{"token": "<thi", "logprob": -0.3}]


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_normalizes_prompt_seeded_reasoning_candidate() -> None:
    terminal = GenerationChunk(
        text_delta="",
        done=True,
        finish_reason="stop",
        candidates=(
            {
                "text": "private reasoning</think>Visible answer",
                "finish_reason": "stop",
                "logprobs": [{"token": "private", "logprob": -0.2}],
            },
        ),
    )

    [normalized] = [chunk async for chunk in suppress_thinking_blocks(_chunks(terminal), start_inside=True)]

    assert normalized.candidates is not None
    assert normalized.candidates[0]["text"] == "Visible answer"
    assert normalized.candidates[0]["logprobs"] is None


@pytest.mark.asyncio
async def test_suppress_gemma_thinking_normalizes_blocking_candidate() -> None:
    terminal = GenerationChunk(
        text_delta="",
        done=True,
        finish_reason="stop",
        candidates=(
            {
                "text": _GEMMA_OPEN + "private reasoning" + _GEMMA_CLOSE + "Visible answer",
                "finish_reason": "stop",
                "logprobs": [{"token": "private", "logprob": -0.2}],
            },
        ),
    )

    [normalized] = [chunk async for chunk in suppress_thinking_blocks(_chunks(terminal), reasoning_format="gemma4")]

    assert normalized.candidates is not None
    assert normalized.candidates[0]["text"] == "Visible answer"
    assert normalized.candidates[0]["logprobs"] is None


def _gemma_prompt(*, thinking: bool, system: bool = True, user: str = "Read it.") -> str:
    head = ""
    if system:
        head = (
            _GEMMA_TURN
            + "system\n"
            + (_GEMMA_THINK + "\n" if thinking else "")
            + "Extract the fields."
            + _GEMMA_END
            + "\n"
        )
    prompt = "<bos>" + head + _GEMMA_TURN + "user\n" + user + _GEMMA_END + "\n" + _GEMMA_TURN + "model\n"
    # With thinking off, Gemma's template closes an empty thought channel itself.
    return prompt if thinking else prompt + _GEMMA_OPEN + _GEMMA_CLOSE


def test_reasoning_is_expected_when_gemma_enables_thinking_without_seeding_the_channel() -> None:
    prompt = _gemma_prompt(thinking=True)
    # The model opens the thought channel itself, so the prompt is not inside one.
    assert reasoning_starts_in_prompt(prompt, "gemma4") is False
    assert reasoning_expected_after_prompt(prompt, "gemma4") is True


def test_reasoning_is_not_expected_for_gemma_without_the_system_thinking_token() -> None:
    assert reasoning_expected_after_prompt(_gemma_prompt(thinking=False), "gemma4") is False
    # The token counts only at the top of the first system turn, not in user text.
    in_user = _gemma_prompt(thinking=False, system=False, user="Please " + _GEMMA_THINK + " hard")
    assert reasoning_expected_after_prompt(in_user.removesuffix(_GEMMA_OPEN + _GEMMA_CLOSE), "gemma4") is False
    # A seeded channel keeps the existing rule.
    assert reasoning_expected_after_prompt("prefix" + _GEMMA_OPEN, "gemma4") is True


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("<|im_start|>assistant\n<think>\n", True),
        ("<|im_start|>assistant\n<think>\n\n</think>\n\n", False),
        ("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", False),
        ("<|im_start|>system\n" + _GEMMA_THINK + "\n<|im_end|>\n<|im_start|>assistant\n", False),
    ],
)
def test_qwen3_reasoning_expectation_keeps_the_prompt_boundary_rule(prompt: str, expected: bool) -> None:
    assert reasoning_expected_after_prompt(prompt, "qwen3") is reasoning_starts_in_prompt(prompt, "qwen3") is expected


# Qwen4's chat encoder ends a thinking prompt with ``<think>`` and a prompt
# whose reasoning effort is off with an empty ``<think></think>``, with no
# padding newline in either case.
_QWEN4_PREFIX = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
_QWEN4_THINKING_PROMPT = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n" + _QWEN4_PREFIX + "<think>"
_QWEN4_OFF_PROMPT = (
    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" + _QWEN4_PREFIX + "<think></think>"
)


@pytest.mark.parametrize(("prompt", "expected"), [(_QWEN4_THINKING_PROMPT, True), (_QWEN4_OFF_PROMPT, False)])
def test_qwen4_reasoning_expectation_follows_the_seeded_think_block(prompt: str, expected: bool) -> None:
    assert reasoning_expected_after_prompt(prompt, "qwen4") is reasoning_starts_in_prompt(prompt, "qwen4") is expected


def test_qwen4_reasoning_parser_resolves_to_its_own_think_boundaries() -> None:
    assert resolve_reasoning_format(None, SimpleNamespace(reasoning_parser="qwen4")) == "qwen4"
    assert REASONING_CONTROL_TOKENS["qwen4"] == ("<think>", "</think>")


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_reasoning", [True, False])
async def test_suppress_qwen4_thinking_keeps_reasoning_out_of_the_answer(keep_reasoning: bool) -> None:
    source = _chunks(
        GenerationChunk(text_delta="14:05 to 16:50 is 2h45m.</th", is_first=True),
        GenerationChunk(text_delta="ink>**2 hours 45 minutes.**"),
        GenerationChunk(text_delta="", done=True, finish_reason="stop", prompt_tokens=51, completion_tokens=20),
    )

    out = [
        chunk
        async for chunk in suppress_thinking_blocks(
            source,
            start_inside=reasoning_starts_in_prompt(_QWEN4_THINKING_PROMPT, "qwen4"),
            reasoning_format="qwen4",
            keep_reasoning=keep_reasoning,
        )
    ]

    assert "".join(chunk.text_delta for chunk in out) == "**2 hours 45 minutes.**"
    expected_reasoning = "14:05 to 16:50 is 2h45m." if keep_reasoning else ""
    assert "".join(chunk.reasoning_delta for chunk in out) == expected_reasoning
    assert out[-1].finish_reason == "stop"


def test_reasoning_starts_in_prompt_uses_family_specific_unmatched_boundary() -> None:
    assert reasoning_starts_in_prompt("prefix" + _GEMMA_OPEN, "gemma4") is True
    assert reasoning_starts_in_prompt("prefix" + _GEMMA_OPEN.removesuffix("thought\n"), "gemma4") is True
    assert reasoning_starts_in_prompt("prefix" + _GEMMA_OPEN.removesuffix("thought\n") + "final\n", "gemma4") is False
    assert reasoning_starts_in_prompt("prefix" + _GEMMA_OPEN + "done" + _GEMMA_CLOSE, "gemma4") is False
    assert reasoning_starts_in_prompt("ordinary prompt", "gemma4") is False


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_closes_upstream_on_client_cancel() -> None:
    closed = False

    async def source() -> AsyncIterator[GenerationChunk]:
        nonlocal closed
        try:
            yield GenerationChunk(text_delta="visible", is_first=True)
            yield GenerationChunk(text_delta="still running")
        finally:
            closed = True

    normalized = suppress_thinking_blocks(source())
    first = await normalized.__anext__()
    assert first.text_delta == "visible"
    await normalized.aclose()

    assert closed is True


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_preserves_selected_terminal_when_close_fails() -> None:
    source = _FailingCloseSource([GenerationChunk(text_delta="visible", done=True, finish_reason="stop")])

    normalized = [chunk async for chunk in suppress_thinking_blocks(source)]

    assert normalized[-1].done is True
    assert normalized[-1].finish_reason == "stop"
    assert source.close_calls == 1


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_surfaces_standalone_close_failure() -> None:
    source = _FailingCloseSource([])

    with pytest.raises(RuntimeError, match="cleanup failed"):
        _ = [chunk async for chunk in suppress_thinking_blocks(source)]

    assert source.close_calls == 1


@pytest.mark.asyncio
async def test_reasoning_consuming_the_whole_budget_keeps_the_length_finish() -> None:
    """Budget exhausted inside a think block: ``length`` already reports the
    truncation, so the terminal keeps it instead of an empty-output error.
    """
    source = _chunks(
        GenerationChunk(text_delta="\n\n", is_first=True),
        GenerationChunk(text_delta="<think>"),
        GenerationChunk(text_delta="private reasoning that never closes"),
        GenerationChunk(text_delta="", done=True, finish_reason="length", completion_tokens=32),
    )

    normalized = [chunk async for chunk in suppress_thinking_blocks(source)]

    assert "".join(chunk.text_delta for chunk in normalized) == "\n\n"
    terminal = normalized[-1]
    assert terminal.done is True
    assert terminal.finish_reason == "length"
    assert terminal.error_code is None
    assert terminal.error_message is None
    assert terminal.completion_tokens == 32


@pytest.mark.asyncio
async def test_reasoning_only_answer_that_stops_stamps_empty_output_error() -> None:
    """#3104/#3136: a model that stops after only private reasoning must not
    settle as a nominally successful empty answer.
    """
    source = _chunks(
        GenerationChunk(text_delta="\n\n", is_first=True),
        GenerationChunk(text_delta="<think>private reasoning</think>"),
        GenerationChunk(text_delta="", done=True, finish_reason="stop", completion_tokens=32),
    )

    normalized = [chunk async for chunk in suppress_thinking_blocks(source)]

    assert "".join(chunk.text_delta for chunk in normalized) == "\n\n"
    terminal = normalized[-1]
    assert terminal.done is True
    assert terminal.finish_reason == "error"
    assert terminal.error_code == "empty_model_output"
    assert terminal.error_message is not None
    assert "reasoning" in terminal.error_message


@pytest.mark.asyncio
async def test_whitespace_only_output_without_reasoning_stamps_empty_output_error() -> None:
    source = _chunks(
        GenerationChunk(text_delta="\n\n", is_first=True),
        GenerationChunk(text_delta="", done=True, finish_reason="stop", completion_tokens=2),
    )

    normalized = [chunk async for chunk in suppress_thinking_blocks(source)]

    terminal = normalized[-1]
    assert terminal.error_code == "empty_model_output"
    assert terminal.error_message is not None
    assert "reasoning" not in terminal.error_message


@pytest.mark.asyncio
async def test_visible_answer_is_not_stamped() -> None:
    source = _chunks(
        GenerationChunk(text_delta="<think>hidden</think>", is_first=True),
        GenerationChunk(text_delta="Visible answer"),
        GenerationChunk(text_delta="", done=True, finish_reason="stop"),
    )

    normalized = [chunk async for chunk in suppress_thinking_blocks(source)]

    assert normalized[-1].error_code is None
    assert "".join(chunk.text_delta for chunk in normalized) == "Visible answer"


@pytest.mark.asyncio
async def test_tool_call_only_stream_is_not_stamped() -> None:
    """A tool-call response legitimately has no visible prose."""
    source = _chunks(
        GenerationChunk(
            text_delta="",
            tool_call_delta=ToolCallDelta(index=0, id="call_1", function_name="lookup"),
        ),
        GenerationChunk(text_delta="", done=True, finish_reason="stop"),
    )

    normalized = [chunk async for chunk in suppress_thinking_blocks(source)]

    assert normalized[-1].error_code is None


@pytest.mark.asyncio
async def test_cancelled_stream_is_not_stamped() -> None:
    source = _chunks(
        GenerationChunk(text_delta="<think>partial", is_first=True),
        GenerationChunk(text_delta="", done=True, finish_reason="cancelled"),
    )

    normalized = [chunk async for chunk in suppress_thinking_blocks(source)]

    assert normalized[-1].error_code is None


@pytest.mark.asyncio
async def test_candidates_with_visible_text_are_not_stamped() -> None:
    """Non-streaming n>1: visible candidate text counts as usable output."""
    terminal = GenerationChunk(
        text_delta="",
        done=True,
        finish_reason="stop",
        candidates=(
            {"index": 0, "text": "<think>hidden</think>Answer A", "finish_reason": "stop"},
            {"index": 1, "text": "Answer B", "finish_reason": "stop"},
        ),
    )

    [normalized] = [chunk async for chunk in suppress_thinking_blocks(_chunks(terminal))]

    assert normalized.error_code is None


@pytest.mark.asyncio
async def test_candidates_all_reasoning_are_stamped() -> None:
    """Non-streaming n>1 where every candidate stopped after reasoning only."""
    terminal = GenerationChunk(
        text_delta="",
        done=True,
        finish_reason="stop",
        candidates=(
            {"index": 0, "text": "<think>reasoning</think>", "finish_reason": "stop"},
            {"index": 1, "text": "<think>more reasoning</think>", "finish_reason": "stop"},
        ),
    )

    [normalized] = [chunk async for chunk in suppress_thinking_blocks(_chunks(terminal))]

    assert normalized.error_code == "empty_model_output"
    assert normalized.error_message is not None
    assert "reasoning" in normalized.error_message


@pytest.mark.asyncio
async def test_truncated_reasoning_candidates_keep_the_length_finish() -> None:
    """Non-streaming n>1 where every candidate ran out of budget while reasoning."""
    terminal = GenerationChunk(
        text_delta="",
        done=True,
        finish_reason="length",
        candidates=(
            {"index": 0, "text": "<think>truncated reasoning", "finish_reason": "length"},
            {"index": 1, "text": "<think>more truncated reasoning", "finish_reason": "length"},
        ),
    )

    [normalized] = [chunk async for chunk in suppress_thinking_blocks(_chunks(terminal))]

    assert normalized.finish_reason == "length"
    assert normalized.error_code is None
    assert [candidate["text"] for candidate in normalized.candidates or ()] == ["", ""]


@pytest.mark.asyncio
async def test_a_truncated_candidate_keeps_a_stop_terminal_unstamped() -> None:
    """SGLang's n>1 terminal reports ``stop`` at the top level; a candidate that
    ran out of budget during reasoning keeps its own ``length`` instead of
    turning the whole answer into an empty-output error.
    """
    terminal = GenerationChunk(
        text_delta="",
        done=True,
        finish_reason="stop",
        candidates=(
            {"index": 0, "text": "<think>truncated reasoning", "finish_reason": "length"},
            {"index": 1, "text": "<think>reasoning</think>", "finish_reason": "stop"},
        ),
    )

    [normalized] = [chunk async for chunk in suppress_thinking_blocks(_chunks(terminal))]

    assert normalized.finish_reason == "stop"
    assert normalized.error_code is None
    assert [candidate["finish_reason"] for candidate in normalized.candidates or ()] == ["length", "stop"]


@pytest.mark.asyncio
async def test_collect_generation_carries_terminal_error_fields() -> None:
    """#3104/#3136: buffered aggregation must not drop the terminal chunk's
    typed error — ``empty_model_output`` keeps a ``stop``/``length``
    finish_reason, so the fields are the only failure signal.
    """
    source = _chunks(
        GenerationChunk(text_delta="\n\n", is_first=True),
        GenerationChunk(
            text_delta="",
            done=True,
            finish_reason="length",
            completion_tokens=2,
            error_code="empty_model_output",
            error_message="model produced no visible output text",
        ),
    )

    result = await collect_generation(source)

    assert result.finish_reason == "length"
    assert result.error_code == "empty_model_output"
    assert result.error_message == "model produced no visible output text"


@pytest.mark.asyncio
async def test_collect_generation_defaults_error_fields_to_none_on_success() -> None:
    source = _chunks(
        GenerationChunk(text_delta="Visible answer", is_first=True),
        GenerationChunk(text_delta="", done=True, finish_reason="stop", prompt_tokens=1, completion_tokens=2),
    )

    result = await collect_generation(source)

    assert result.text == "Visible answer"
    assert result.error_code is None
    assert result.error_message is None


@pytest.mark.asyncio
async def test_collect_generation_closes_terminal_input_exactly_once() -> None:
    source = _CloseTrackingSource([GenerationChunk(text_delta="done", done=True, finish_reason="stop")])

    result = await collect_generation(source)

    assert result.text == "done"
    assert source.close_calls == 1


@pytest.mark.asyncio
async def test_collect_generation_closes_input_and_preserves_iterator_error() -> None:
    source = _CloseTrackingSource([], error=RuntimeError("primary iterator failure"))

    with pytest.raises(RuntimeError, match="primary iterator failure"):
        await collect_generation(source)

    assert source.close_calls == 1


@pytest.mark.asyncio
async def test_collect_generation_closes_input_on_cancellation() -> None:
    source = _CloseTrackingSource([])
    task = asyncio.create_task(collect_generation(source))
    await asyncio.wait_for(source.next_started.wait(), timeout=1.0)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert source.close_calls == 1


@pytest.mark.asyncio
async def test_collect_generation_preserves_selected_result_when_close_fails() -> None:
    source = _FailingCloseSource([GenerationChunk(text_delta="done", done=True, finish_reason="stop")])

    result = await collect_generation(source)

    assert result.text == "done"
    assert source.close_calls == 1


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_keeps_reasoning_only_when_asked() -> None:
    raw = "<think>private chain</think>Visible answer"
    deltas = [GenerationChunk(text_delta=char, is_first=index == 0) for index, char in enumerate(raw)]
    terminal = GenerationChunk(
        text_delta="",
        done=True,
        finish_reason="stop",
        prompt_tokens=3,
        completion_tokens=11,
        candidates=({"text": "<think>why</think>one", "finish_reason": "stop", "logprobs": None},),
    )

    kept = [chunk async for chunk in suppress_thinking_blocks(_chunks(*deltas, terminal), keep_reasoning=True)]
    dropped = [chunk async for chunk in suppress_thinking_blocks(_chunks(*deltas, terminal))]

    assert "".join(chunk.text_delta for chunk in kept) == "Visible answer"
    assert "".join(chunk.reasoning_delta for chunk in kept) == "private chain"
    assert kept[-1].candidates == (
        {"text": "one", "finish_reason": "stop", "logprobs": None, "reasoning_content": "why"},
    )
    assert "".join(chunk.text_delta for chunk in dropped) == "Visible answer"
    assert all(not chunk.reasoning_delta for chunk in dropped)
    assert dropped[-1].candidates == ({"text": "one", "finish_reason": "stop", "logprobs": None},)


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_keeps_truncated_reasoning_when_asked() -> None:
    source = _chunks(
        GenerationChunk(text_delta="<think>cut off mid", is_first=True),
        GenerationChunk(text_delta="", done=True, finish_reason="length", prompt_tokens=3, completion_tokens=4),
    )

    kept = [chunk async for chunk in suppress_thinking_blocks(source, keep_reasoning=True)]

    assert "".join(chunk.reasoning_delta for chunk in kept) == "cut off mid"
    assert "".join(chunk.text_delta for chunk in kept) == ""
    assert kept[-1].finish_reason == "length"
    assert kept[-1].error_code is None


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_keeps_text_before_the_reasoning_that_follows_it() -> None:
    source = _chunks(
        GenerationChunk(text_delta="Hello <think>x</think> world", is_first=True),
        GenerationChunk(text_delta="", done=True, finish_reason="stop", prompt_tokens=3, completion_tokens=8),
    )

    kept = [chunk async for chunk in suppress_thinking_blocks(source, keep_reasoning=True)]

    assert [(chunk.reasoning_delta, chunk.text_delta) for chunk in kept if not chunk.done] == [
        ("", "Hello "),
        ("x", " world"),
    ]
    assert [chunk.is_first for chunk in kept if not chunk.done] == [True, False]
    assert kept[-1].done
    assert kept[-1].error_code is None


async def _words(text: str) -> int:
    return len(text.split())


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_reasoning", [False, True])
async def test_suppress_thinking_blocks_counts_the_hidden_reasoning_of_every_choice(keep_reasoning: bool) -> None:
    source = _chunks(
        GenerationChunk(text_delta="<think>one two", is_first=True),
        GenerationChunk(text_delta=" three</think>answer here"),
        GenerationChunk(text_delta="<think>four</think>other", choice_index=1),
        GenerationChunk(text_delta="", done=True, finish_reason="stop", prompt_tokens=3, completion_tokens=12),
    )

    out = [
        chunk async for chunk in suppress_thinking_blocks(source, keep_reasoning=keep_reasoning, count_tokens=_words)
    ]

    assert "".join(chunk.text_delta for chunk in out if chunk.choice_index == 0) == "answer here"
    assert (out[-1].completion_tokens, out[-1].reasoning_tokens) == (12, 4)
    assert bool("".join(chunk.reasoning_delta for chunk in out)) is keep_reasoning


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_counts_candidate_reasoning_and_clamps_to_the_completion() -> None:
    terminal = GenerationChunk(
        text_delta="",
        done=True,
        finish_reason="stop",
        prompt_tokens=3,
        completion_tokens=3,
        candidates=(
            {"text": "<think>a b c</think>one", "finish_reason": "stop", "logprobs": None},
            {"text": "<think>d e</think>two", "finish_reason": "stop", "logprobs": None},
        ),
    )

    [out] = [chunk async for chunk in suppress_thinking_blocks(_chunks(terminal), count_tokens=_words)]

    assert out.reasoning_tokens == 3
    assert all("reasoning_content" not in candidate for candidate in out.candidates or ())


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_adds_the_hidden_reasoning_to_a_count_the_terminal_carries() -> None:
    source = _chunks(
        GenerationChunk(text_delta="<think>one two</think>answer", is_first=True),
        GenerationChunk(
            text_delta="", done=True, finish_reason="stop", prompt_tokens=3, completion_tokens=9, reasoning_tokens=4
        ),
    )

    out = [chunk async for chunk in suppress_thinking_blocks(source, count_tokens=_words)]

    assert out[-1].reasoning_tokens == 6


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_reports_no_count_when_counting_fails() -> None:
    async def failing(text: str) -> int:
        raise ValueError("cannot encode")

    source = _chunks(
        GenerationChunk(text_delta="<think>one two</think>answer", is_first=True),
        GenerationChunk(
            text_delta="", done=True, finish_reason="stop", prompt_tokens=3, completion_tokens=9, reasoning_tokens=4
        ),
    )

    out = [chunk async for chunk in suppress_thinking_blocks(source, count_tokens=failing)]

    assert "".join(chunk.text_delta for chunk in out) == "answer"
    assert (out[-1].finish_reason, out[-1].error_code, out[-1].reasoning_tokens) == ("stop", None, None)
    assert (out[-1].prompt_tokens, out[-1].completion_tokens) == (3, 9)


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_reports_zero_for_a_reasoning_model_that_did_not_reason() -> None:
    source = _chunks(
        GenerationChunk(text_delta="answer", is_first=True),
        GenerationChunk(text_delta="", done=True, finish_reason="stop", prompt_tokens=3, completion_tokens=1),
    )

    out = [chunk async for chunk in suppress_thinking_blocks(source, count_tokens=_words)]

    assert out[-1].reasoning_tokens == 0


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_reports_no_count_when_reasoning_is_disabled_and_none_was_hidden() -> None:
    def source(text: str) -> AsyncIterator[GenerationChunk]:
        return _chunks(
            GenerationChunk(text_delta=text, is_first=True),
            GenerationChunk(text_delta="", done=True, finish_reason="stop", prompt_tokens=3, completion_tokens=4),
        )

    silent = [c async for c in suppress_thinking_blocks(source("answer"), count_tokens=_words, report_zero=False)]
    stray = [
        c
        async for c in suppress_thinking_blocks(
            source("<think>one two</think>answer"), count_tokens=_words, report_zero=False
        )
    ]

    assert silent[-1].reasoning_tokens is None
    assert stray[-1].reasoning_tokens == 2


@pytest.mark.asyncio
async def test_suppress_thinking_blocks_without_a_counter_keeps_the_terminal_reasoning_count() -> None:
    upstream = GenerationChunk(
        text_delta="", done=True, finish_reason="stop", prompt_tokens=3, completion_tokens=9, reasoning_tokens=4
    )
    counted = [
        chunk
        async for chunk in suppress_thinking_blocks(
            _chunks(GenerationChunk(text_delta="<think>one two</think>answer", is_first=True), upstream)
        )
    ]
    cancelled = GenerationChunk(text_delta="", done=True, finish_reason="cancelled")
    unknown = [
        chunk
        async for chunk in suppress_thinking_blocks(
            _chunks(GenerationChunk(text_delta="<think>one</think>", is_first=True), cancelled), count_tokens=_words
        )
    ]

    assert counted[-1].reasoning_tokens == 4
    assert unknown[-1].reasoning_tokens is None


async def _visible_stop(*chunks: GenerationChunk, stop: list[str]) -> list[GenerationChunk]:
    return [chunk async for chunk in apply_visible_stop(_chunks(*chunks), stop)]


def _done(finish_reason: str = "stop", **fields: object) -> GenerationChunk:
    return GenerationChunk(text_delta="", done=True, finish_reason=finish_reason, completion_tokens=9, **fields)


@pytest.mark.asyncio
async def test_visible_stop_cuts_the_answer_before_the_earliest_match() -> None:
    out = await _visible_stop(
        GenerationChunk(text_delta="1\n2\n", is_first=True, logprobs=({"token": "1"},)),
        GenerationChunk(text_delta="3\n4\n5\n6", logprobs=({"token": "3"},)),
        GenerationChunk(text_delta="\n7"),
        _done("length"),
        stop=["6", "5"],
    )

    assert "".join(chunk.text_delta for chunk in out) == "1\n2\n3\n4\n"
    assert out[0].logprobs == ({"token": "1"},)
    assert out[1].logprobs is None
    assert out[-1].finish_reason == "stop"
    assert out[-1].completion_tokens == 9


@pytest.mark.asyncio
async def test_visible_stop_holds_a_possible_match_until_the_next_chunk_decides_it() -> None:
    matched = await _visible_stop(
        GenerationChunk(text_delta="answer EN", is_first=True),
        GenerationChunk(text_delta="D more"),
        _done(),
        stop=["END"],
    )
    assert [chunk.text_delta for chunk in matched] == ["answer ", "", ""]

    released = await _visible_stop(
        GenerationChunk(text_delta="answer EN", is_first=True),
        GenerationChunk(text_delta="Ds"),
        _done(),
        stop=["END "],
    )
    assert "".join(chunk.text_delta for chunk in released) == "answer ENDs"
    assert [chunk.is_first for chunk in released] == [True, False, False]

    flushed = await _visible_stop(GenerationChunk(text_delta="answer EN"), _done(), stop=["END"])
    assert "".join(chunk.text_delta for chunk in flushed) == "answer EN"


@pytest.mark.asyncio
async def test_visible_stop_drops_tool_calls_after_the_match_and_reports_stop() -> None:
    call = ToolCallDelta(index=0, id="call-1", function_name="lookup", arguments_delta="{}")
    out = await _visible_stop(
        GenerationChunk(text_delta="before STOP after", is_first=True),
        GenerationChunk(text_delta="", tool_call_delta=call),
        _done("tool_calls"),
        stop=["STOP"],
    )

    assert "".join(chunk.text_delta for chunk in out) == "before "
    assert all(chunk.tool_call_delta is None for chunk in out)
    assert out[-1].finish_reason == "stop"


@pytest.mark.asyncio
async def test_visible_stop_rewrites_each_buffered_candidate() -> None:
    out = await _visible_stop(
        _done(
            "length",
            candidates=(
                {"text": "one STOP two", "finish_reason": "length", "logprobs": ({"token": "one"},)},
                {"text": "no match", "finish_reason": "length", "logprobs": None},
            ),
        ),
        stop=["STOP"],
    )

    assert out[-1].candidates == (
        {"text": "one ", "finish_reason": "stop", "logprobs": None},
        {"text": "no match", "finish_reason": "length", "logprobs": None},
    )


@pytest.mark.asyncio
async def test_visible_stop_leaves_reasoning_and_errors_alone() -> None:
    out = await _visible_stop(
        GenerationChunk(text_delta="", reasoning_delta="STOP inside reasoning"),
        _done("error", error_code="empty_model_output", error_message="model produced no visible output text"),
        stop=["STOP"],
    )

    assert out[0].reasoning_delta == "STOP inside reasoning"
    assert (out[-1].finish_reason, out[-1].error_code) == ("error", "empty_model_output")


@pytest.mark.asyncio
async def test_reasoning_that_contains_the_stop_sequence_keeps_the_visible_answer() -> None:
    """A stop sequence that appears only in private reasoning ends nothing.

    Applied after reasoning is separated, the match lands in the answer, so a
    response with visible text is never reported as ``empty_model_output``.
    """
    source = _chunks(
        GenerationChunk(text_delta="Count 1, 2, 3, 4, 5.</think>1\n2\n3\n4\n", is_first=True),
        GenerationChunk(text_delta="5\n6\n"),
        _done(),
    )

    out = [chunk async for chunk in apply_visible_stop(suppress_thinking_blocks(source, start_inside=True), ["5"])]

    assert "".join(chunk.text_delta for chunk in out) == "1\n2\n3\n4\n"
    assert (out[-1].finish_reason, out[-1].error_code) == ("stop", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("layout", [["abc"], ["ab", "c"], ["a", "b", "c"]])
async def test_visible_stop_prefers_the_earliest_match_however_the_text_is_split(layout: list[str]) -> None:
    out = await _visible_stop(
        *(GenerationChunk(text_delta=part) for part in ["x", *layout, "d"]),
        _done(),
        stop=["abc", "b"],
    )

    assert "".join(chunk.text_delta for chunk in out) == "x"
    assert out[-1].finish_reason == "stop"


@pytest.mark.asyncio
async def test_visible_stop_without_a_sequence_passes_through_and_closes_the_source() -> None:
    class Source:
        closed = False

        def __init__(self) -> None:
            self._chunks = iter([GenerationChunk(text_delta="answer"), _done()])

        def __aiter__(self) -> Source:
            return self

        async def __anext__(self) -> GenerationChunk:
            try:
                return next(self._chunks)
            except StopIteration:
                raise StopAsyncIteration from None

        async def aclose(self) -> None:
            self.closed = True

    source = Source()
    wrapper = apply_visible_stop(source, [""])
    first = await anext(wrapper)
    await wrapper.aclose()

    assert first.text_delta == "answer"
    assert source.closed


@pytest.mark.asyncio
async def test_visible_stop_drops_logprobs_when_held_text_is_released() -> None:
    out = await _visible_stop(
        GenerationChunk(text_delta="x", logprobs=({"token": "x1"},)),
        GenerationChunk(text_delta="x", logprobs=({"token": "x2"},)),
        _done(),
        stop=["xy"],
    )

    assert [(chunk.text_delta, chunk.logprobs) for chunk in out[:2]] == [("", None), ("x", None)]
    assert "".join(chunk.text_delta for chunk in out) == "xx"


@pytest.mark.asyncio
@pytest.mark.parametrize(("held", "expected"), [("ab", "a"), ("a", "a")])
async def test_visible_stop_resolves_another_choice_held_text_at_the_terminal(held: str, expected: str) -> None:
    out = await _visible_stop(
        GenerationChunk(text_delta=held, choice_index=1),
        _done(),
        stop=["abc", "b"],
    )

    assert "".join(chunk.text_delta for chunk in out if chunk.choice_index == 1) == expected


@pytest.mark.asyncio
async def test_visible_stop_reports_stop_when_the_terminal_resolves_the_last_choice() -> None:
    out = await _visible_stop(
        GenerationChunk(text_delta="answer b", choice_index=0),
        GenerationChunk(text_delta="ab", choice_index=1),
        _done("length"),
        stop=["abc", "b"],
    )

    assert out[-1].finish_reason == "stop"

    unmatched = await _visible_stop(
        GenerationChunk(text_delta="answer b", choice_index=0),
        GenerationChunk(text_delta="a", choice_index=1),
        _done("length"),
        stop=["abc", "b"],
    )

    assert unmatched[-1].finish_reason == "length"
