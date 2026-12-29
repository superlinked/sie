"""OpenAI Agents SDK guardrails that check messages and answers with a decision model on SIE."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import nullcontext
from typing import Any
from weakref import WeakValueDictionary

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    OpenAIChatCompletionsModel,
    OutputGuardrailTripwireTriggered,
    RunContextWrapper,
    Runner,
    Session,
    TResponseInputItem,
    input_guardrail,
    output_guardrail,
    set_tracing_disabled,
)
from openai import AsyncOpenAI
from pydantic_core import to_json

from policy_check import PolicyCheck, Side, Verdict, content_text

policy_check = PolicyCheck()
# More items than any session has. Without a number, a session with a limit of its own returns only its newest items.
ALL = 1_000_000
# One lock for each chat that has a turn at the moment. A lock works in one event loop only.
turns: WeakValueDictionary[tuple[int, str], asyncio.Lock] = WeakValueDictionary()


def user_texts(items: str | list[TResponseInputItem]) -> list[str]:
    """The text of every user message in ``items``."""
    if isinstance(items, str):
        return [items]
    return [content_text(item.get("content"), " ") for item in items if item.get("role") == "user"]


async def first_stop(texts: list[str], side: Side) -> GuardrailFunctionOutput:
    verdict = Verdict()
    for text in texts:
        verdict = await policy_check.acheck(text, side)
        if not verdict.allowed:
            break
    return GuardrailFunctionOutput(output_info=verdict, tripwire_triggered=not verdict.allowed)


# run_in_parallel=False: the chat model is not called before the message has passed.
@input_guardrail(run_in_parallel=False)
async def policy_input(
    _context: RunContextWrapper[Any], _agent: Agent[Any], items: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    return await first_stop(user_texts(items), "input")


@output_guardrail
async def policy_output(_context: RunContextWrapper[Any], _agent: Agent[Any], output: Any) -> GuardrailFunctionOutput:
    # An agent with an output_type gives an object.
    text = output if isinstance(output, str) else to_json(output, fallback=str).decode()
    return await first_stop([text], "output")


def build_agent() -> Agent[Any]:
    client = AsyncOpenAI(
        base_url=os.environ.get("CHAT_BASE_URL", "http://127.0.0.1:9000/v1"),
        api_key=os.environ.get("CHAT_API_KEY", "local"),
    )
    return Agent(
        name="Assistant",
        instructions="Answer in one sentence.",
        model=OpenAIChatCompletionsModel(model=os.environ.get("CHAT_MODEL", "stand-in"), openai_client=client),
        input_guardrails=[policy_input],
        output_guardrails=[policy_output],
    )


async def ask(agent: Agent[Any], message: str, session: Session | None = None) -> str:
    """The answer to show the user: the agent's own, or the text for a stopped run."""
    turn: Any = nullcontext()
    if session:
        await session.get_items(limit=1)  # some sessions have no id before their first call
        # The next turn of a chat waits, so that a turn removes only its own items.
        turn = turns.setdefault((id(asyncio.get_running_loop()), session.session_id), asyncio.Lock())
    async with turn:
        stored = len(await session.get_items(limit=ALL)) if session else 0
        try:
            return (await Runner.run(agent, message, session=session)).final_output
        except BaseException as stop:
            if session:
                # The SDK keeps the message of a run without an answer. Every later turn would stop on it again.
                for _ in range(len(await session.get_items(limit=ALL)) - stored):
                    await session.pop_item()
            if not isinstance(stop, InputGuardrailTripwireTriggered | OutputGuardrailTripwireTriggered):
                raise
            verdict = stop.guardrail_result.output.output_info
            # The SDK removes the verdict when the answer was the result of a tool.
            return verdict.message if verdict else policy_check.config["messages"]["blocked"]


if __name__ == "__main__":
    set_tracing_disabled(True)
    print(asyncio.run(ask(build_agent(), " ".join(sys.argv[1:]) or "What are your opening hours?")))
