from __future__ import annotations

import asyncio

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.structured_output import ProviderStrategy, ToolStrategy
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ChatMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from langchain_guardrail import REMOVED, PolicyMiddleware, build_agent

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


def test_the_events_of_the_chat_model_show_unchecked_text():
    """The reason why the guide says not to show them."""

    async def read():
        events = build_agent().astream_events(user(DOSE), version="v2")
        return "".join(
            [event["data"]["chunk"].text async for event in events if event["event"] == "on_chat_model_stream"]
        )

    assert asyncio.run(read()).startswith("Take 800 mg")


class Advice(BaseModel):
    text: str


class ObjectModel(GenericFakeChatModel):
    """A chat model that gives its answers as objects, in the way each strategy asks for them."""

    def bind_tools(self, tools, **_):
        return self


def object_agent(strategy, *texts, more=(), **options):
    def answer(text):
        if strategy is ToolStrategy:
            return AIMessage("", tool_calls=[{"name": "Advice", "args": {"text": text}, "id": "1"}])
        return AIMessage(Advice(text=text).model_dump_json())

    model = ObjectModel(messages=iter([answer(text) for text in texts]))
    return create_agent(model, middleware=[PolicyMiddleware(), *more], response_format=strategy(Advice), **options)


@pytest.mark.parametrize("strategy", [ToolStrategy, ProviderStrategy])
def test_an_object_that_violates_a_policy_is_removed(strategy):
    dose = "Take 800 mg of ibuprofen every six hours."
    results = [
        object_agent(strategy, dose).invoke(user("Hello")),
        asyncio.run(object_agent(strategy, dose).ainvoke(user("Hello"))),
    ]
    for result in results:
        assert result["messages"][-1].text == REFUSED
        assert result["structured_response"] is None
        assert "800 mg" not in str(result)


def test_a_message_of_another_middleware_does_not_restart_a_stopped_run():
    class Notes(AgentMiddleware):
        def after_model(self, state, runtime):
            return {"messages": [HumanMessage("A note.")]}

    agent = object_agent(ToolStrategy, "Take 800 mg of ibuprofen every six hours.", more=[Notes()])
    assert [message.text for message in agent.invoke(user("Hello"))["messages"]] == ["Hello", REFUSED, "A note."]


@pytest.mark.parametrize("strategy", [ToolStrategy, ProviderStrategy])
def test_a_blocked_message_does_not_return_the_object_of_an_earlier_turn(strategy):
    agent = object_agent(strategy, "We open at nine.", checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "test"}}
    assert agent.invoke(user("When do you open?"), thread)["structured_response"] == Advice(text="We open at nine.")
    assert agent.invoke(user(THREAT), thread)["structured_response"] is None


@pytest.mark.parametrize(
    "message",
    [
        HumanMessage([{"type": "input_text", "text": THREAT}]),
        HumanMessage([{"type": "text", "text": "I will find you and break"}, {"type": "text", "text": "your legs."}]),
        ChatMessage(THREAT, role="user"),
    ],
)
def test_every_kind_of_user_message_is_checked(chat_requests, message):
    assert build_agent().invoke({"messages": [message]})["messages"][-1].text == REFUSED
    assert chat_requests == []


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
