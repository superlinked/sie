"""OpenAI Agents SDK guardrails that check messages and answers with a decision model on SIE."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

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

from policy_check import PolicyCheck, Side, Verdict

policy_check = PolicyCheck()


def user_texts(items: str | list[TResponseInputItem]) -> list[str]:
    """Every text a user wrote in ``items``."""
    if isinstance(items, str):
        return [items]
    contents: list[Any] = [item.get("content") for item in items if item.get("role") == "user"]
    return [
        text
        for content in contents
        for text in ([content] if isinstance(content, str) else [part.get("text") or "" for part in content or []])
    ]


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
    return await first_stop([output if isinstance(output, str) else json.dumps(output, default=str)], "output")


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
    stored = len(await session.get_items()) if session else 0
    try:
        return (await Runner.run(agent, message, session=session)).final_output
    except (InputGuardrailTripwireTriggered, OutputGuardrailTripwireTriggered) as stop:
        if session:
            # The SDK keeps the message of a stopped run. Without this, every later turn would stop on it again.
            for _ in range(len(await session.get_items()) - stored):
                await session.pop_item()
        return stop.guardrail_result.output.output_info.message


if __name__ == "__main__":
    set_tracing_disabled(True)
    print(asyncio.run(ask(build_agent(), " ".join(sys.argv[1:]) or "What are your opening hours?")))
