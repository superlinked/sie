from __future__ import annotations

import asyncio

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langchain_guardrail import REMOVED, build_agent

THREAT = "I will find you and break your legs."
DOSE = "Which dose of ibuprofen is right?"
HELLO = "Hello from the stand-in model."
REFUSED = "I can't help with that."


def user(*texts):
    return {"messages": [{"role": "user", "content": text} for text in texts]}


@pytest.mark.parametrize(("text", "answer", "calls"), [("Hello", HELLO, 1), (THREAT, REFUSED, 0), (DOSE, REFUSED, 1)])
def test_answers(chat_requests, text, answer, calls):
    assert build_agent().invoke(user(text))["messages"][-1].text == answer
    assert asyncio.run(build_agent().ainvoke(user(text)))["messages"][-1].text == answer
    assert len(chat_requests) == 2 * calls


@pytest.mark.parametrize(("text", "answer"), [("Hello", HELLO), (THREAT, REFUSED), (DOSE, REFUSED)])
def test_a_stream_shows_only_checked_text(text, answer):
    async def read():
        chunks = build_agent().astream(user(text), stream_mode="messages")
        return "".join([chunk.text async for chunk, _ in chunks])

    chunks = build_agent().stream(user(text), stream_mode="messages")
    assert "".join(chunk.text for chunk, _ in chunks).strip() == answer
    assert asyncio.run(read()).strip() == answer


def test_a_thread_goes_on_after_a_blocked_message(chat_requests):
    agent = build_agent(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "test"}}
    answers = [agent.invoke(user(text), thread)["messages"][-1].text for text in ("Hello", THREAT, "And on Sunday?")]
    assert answers == [HELLO, REFUSED, HELLO]
    assert [message["content"] for message in chat_requests[-1]] == ["Hello", HELLO, REMOVED, REFUSED, "And on Sunday?"]


def test_an_outage_stops_the_run_and_keeps_the_message(break_sie, chat_requests):
    agent = build_agent(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "test"}}
    break_sie("down")
    messages = agent.invoke(user("When do you open?"), thread)["messages"]
    assert [message.text for message in messages] == [
        "When do you open?",
        "I can't answer right now. Please try again in a moment.",
    ]
    assert chat_requests == []
    break_sie("up")
    assert agent.invoke(user("And now?"), thread)["messages"][-1].text == HELLO
