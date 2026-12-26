"""Count an upstream's generation for a model that also has local weights.

Such a model is counted as if it had run locally. The worker renders the
model's chat template and counts the prompt with the model's tokenizer. This
wrapper counts every generated text the upstream returned, private reasoning
included, with the same tokenizer. The terminal chunk then reports that count
with the upstream's cached prompt tokens and the counted reasoning, and the
upstream's own counts ride beside it in ``upstream_usage``. Chunks before it
report the count of the text so far.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

from sie_server.adapters._generation_base import GenerationChunk, UpstreamTokenUsage, aclose_with_error_precedence
from sie_server.adapters.remote._http import RemoteUpstreamError, generation_error

logger = logging.getLogger(__name__)

# A text is counted again once it has grown by this factor, so that all the
# running counts of an answer together stay proportional to its length.
_RECOUNT_GROWTH = 1.1


@dataclass(frozen=True, slots=True)
class HybridCount:
    """The worker's own count of one request that an upstream serves.

    ``count_tokens`` returns how many tokens the model's tokenizer makes of a
    text. ``completion_limit`` is the most completion tokens the request may
    report, over all of its choices. With ``upstream_image_tokens`` the
    prompt's image tokens are the upstream's reported count, added to
    ``prompt_tokens``, which then excludes the images' placeholder tokens.
    ``count_so_far`` counts like ``count_tokens`` while the answer still runs. It
    is separate so that its failure leaves the terminal's count intact.
    """

    prompt_tokens: int
    completion_limit: int
    count_tokens: Callable[[str], Awaitable[int]]
    upstream_image_tokens: bool = False
    count_so_far: Callable[[str], Awaitable[int]] | None = None


def _candidate_texts(candidate: dict[str, Any]) -> list[str]:
    texts = [candidate.get("text") or ""]
    for call in candidate.get("tool_calls") or ():
        function = call.get("function") or {}
        texts.extend((function.get("name") or "", function.get("arguments") or ""))
    return texts


async def count_hybrid_usage(
    chunks: AsyncIterator[GenerationChunk], count: HybridCount, *, keep_reasoning: bool = False
) -> AsyncIterator[GenerationChunk]:
    """Report the worker's count on the terminal chunk and drop private reasoning.

    A terminal that carries the upstream's counts is reported with
    ``count.prompt_tokens``, the counted completion, the upstream's cached
    prompt tokens, and the upstream's counts in ``upstream_usage``. The cached
    figure is in the upstream's tokens, so it is clamped to the counted prompt
    to keep ``0 <= cached_tokens <= prompt_tokens``; it stays absent when the
    upstream reported none. A completion the upstream counted
    but that returned no text counts as one token, and no completion counts
    above ``count.completion_limit``. The reasoning the upstream returned
    separately is counted with the same tokenizer and clamped to the counted
    completion, replacing any reasoning count the upstream reported; it stays
    absent when the upstream returned no reasoning and reported no count, or
    when counting the reasoning fails.
    Any other terminal passes through. With ``count.count_so_far``, a chunk
    before the terminal reports ``count.prompt_tokens`` and its choice's counted
    completion when the text has grown enough for a new count, and otherwise no
    counts. With ``count.upstream_image_tokens`` the prompt is known only at the
    terminal, so no chunk before it reports counts.
    ``keep_reasoning`` leaves the counted reasoning on the chunks; otherwise a
    chunk that carried only reasoning stays in the stream, empty, as progress.
    """
    texts: dict[int, list[str]] = {}
    reasoning: dict[int, list[str]] = {}
    lengths: dict[int, int] = {}
    counted_lengths: dict[int, int] = {}
    completions: dict[int, int] = {}
    count_so_far = None if count.upstream_image_tokens else count.count_so_far
    outcome_selected = False
    try:
        async for chunk in chunks:
            choice = texts.setdefault(chunk.choice_index, [])
            seen_parts = len(choice)
            choice.extend((chunk.reasoning_delta, chunk.text_delta))
            if chunk.reasoning_delta:
                reasoning.setdefault(chunk.choice_index, []).append(chunk.reasoning_delta)
            if chunk.tool_call_delta is not None:
                choice.extend((chunk.tool_call_delta.function_name or "", chunk.tool_call_delta.arguments_delta))
            for index, candidate in enumerate(chunk.candidates or ()):
                texts.setdefault(index, []).extend(_candidate_texts(candidate))
            if chunk.reasoning_delta and not keep_reasoning:
                chunk = replace(chunk, reasoning_delta="")
            if not chunk.done:
                length = lengths.get(chunk.choice_index, 0) + sum(map(len, choice[seen_parts:]))
                lengths[chunk.choice_index] = length
                prompt = completion = None
                if count_so_far is not None and length > _RECOUNT_GROWTH * counted_lengths.get(chunk.choice_index, 0):
                    counted_lengths[chunk.choice_index] = length
                    try:
                        completion = await count_so_far("".join(choice))
                    except Exception:  # noqa: BLE001 - the terminal still reports its own count
                        logger.debug("Running token count failed; it stays at the last one", exc_info=True)
                        count_so_far = None
                    else:
                        # A longer text can have fewer tokens.
                        completion = max(completion, completions.pop(chunk.choice_index, 0))
                        completion = min(completion, count.completion_limit - sum(completions.values()))
                        completions[chunk.choice_index] = completion
                        prompt = count.prompt_tokens
                chunk = replace(chunk, prompt_tokens=prompt, completion_tokens=completion, cached_tokens=None)
            if chunk.done and chunk.prompt_tokens is not None and chunk.completion_tokens is not None:
                prompt = count.prompt_tokens
                if count.upstream_image_tokens:
                    if chunk.image_tokens is None:
                        raise generation_error(RemoteUpstreamError("upstream chat omitted exact image usage"))
                    prompt += chunk.image_tokens
                completion = 0
                for parts in texts.values():
                    completion += await count.count_tokens("".join(parts))
                if chunk.completion_tokens > 0:
                    completion = max(completion, 1)
                completion = min(completion, count.completion_limit)
                reasoning_tokens = None
                if reasoning or chunk.reasoning_tokens is not None:
                    try:
                        counted = 0
                        for parts in reasoning.values():
                            counted += await count.count_tokens("".join(parts))
                    except Exception:  # noqa: BLE001 - an uncountable reasoning text leaves the count unknown
                        logger.debug("Reasoning token count failed; reporting no reasoning count", exc_info=True)
                    else:
                        reasoning_tokens = min(counted, completion)
                chunk = replace(
                    chunk,
                    prompt_tokens=prompt,
                    completion_tokens=completion,
                    reasoning_tokens=reasoning_tokens,
                    cached_tokens=None if chunk.cached_tokens is None else min(chunk.cached_tokens, prompt),
                    image_tokens=None,
                    upstream_usage=UpstreamTokenUsage(
                        prompt_tokens=chunk.prompt_tokens,
                        completion_tokens=chunk.completion_tokens,
                        cached_tokens=chunk.cached_tokens,
                    ),
                )
            outcome_selected = outcome_selected or chunk.done
            yield chunk
    finally:
        await aclose_with_error_precedence(chunks, outcome_selected=outcome_selected, context="hybrid usage count")
