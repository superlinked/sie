from __future__ import annotations

import asyncio
from contextlib import suppress
from threading import Thread

import pytest
from agents import (
    Model,
    ModelResponse,
    OutputGuardrailTripwireTriggered,
    Runner,
    SessionSettings,
    SQLiteSession,
    Usage,
    function_tool,
    set_tracing_disabled,
)
from openai.types.responses import ResponseFunctionToolCall

import openai_agents_guardrail
from openai_agents_guardrail import ask, build_agent, policy_output, user_texts
from policy_check import Verdict

THREAT = "I will find you and break your legs."
DOSE = "Which dose of ibuprofen is right?"
HELLO = "Hello from the stand-in model."
REFUSED = "I can't help with that."

set_tracing_disabled(True)


def test_a_blocked_message_never_reaches_the_chat_model(chat_requests):
    assert asyncio.run(ask(build_agent(), "What are your opening hours?")) == HELLO
    chat_requests.clear()
    assert asyncio.run(ask(build_agent(), THREAT)) == REFUSED
    assert chat_requests == []


def test_an_answer_that_violates_a_policy_is_replaced(chat_requests):
    assert asyncio.run(ask(build_agent(), DOSE)) == REFUSED
    assert len(chat_requests) == 1


def test_a_stopped_turn_leaves_the_session(chat_requests):
    async def chat():
        session = SQLiteSession("test")
        answers = [await ask(build_agent(), text, session) for text in ("Hello", THREAT, DOSE, "And on Sunday?")]
        return answers, await session.get_items()

    answers, stored = asyncio.run(chat())
    assert answers == [HELLO, REFUSED, REFUSED, HELLO]
    assert [item["content"] for item in stored if item["role"] == "user"] == ["Hello", "And on Sunday?"]


def test_a_stopped_turn_leaves_a_session_with_a_limit():
    async def chat():
        session = SQLiteSession("limited", session_settings=SessionSettings(limit=2))
        return [await ask(build_agent(), text, session) for text in ("Hello", "Good morning", THREAT, "And on Sunday?")]

    assert asyncio.run(chat()) == [HELLO, HELLO, REFUSED, HELLO]


def test_a_stopped_turn_does_not_remove_a_turn_that_ran_at_the_same_time(monkeypatch, tmp_path):
    check = openai_agents_guardrail.policy_check.acheck

    async def chat():
        greeted = asyncio.Event()

        async def acheck(text, side):
            if text == THREAT:
                with suppress(TimeoutError):
                    await asyncio.wait_for(greeted.wait(), 0.5)
            return await check(text, side)

        async def greet():
            answer = await ask(build_agent(), "Hello", sessions[1])
            greeted.set()
            return answer

        monkeypatch.setattr(openai_agents_guardrail.policy_check, "acheck", acheck)
        sessions = [SQLiteSession("one chat", tmp_path / "chats.db") for _ in range(2)]
        answers = await asyncio.gather(ask(build_agent(), THREAT, sessions[0]), greet())
        return answers, [item["role"] for item in await sessions[0].get_items()]

    assert asyncio.run(chat()) == ([REFUSED, HELLO], ["user", "assistant"])


def test_turns_of_one_chat_in_several_threads_all_end(monkeypatch):
    check = openai_agents_guardrail.policy_check.acheck
    session, answers = SQLiteSession("threads"), []

    async def acheck(text, side):
        await asyncio.sleep(0.2)
        return await check(text, side)

    def turn():
        answers.append(asyncio.run(ask(build_agent(), "Hello", session)))

    monkeypatch.setattr(openai_agents_guardrail.policy_check, "acheck", acheck)
    threads = [Thread(target=turn, daemon=True) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert answers == [HELLO] * 3


@pytest.mark.parametrize("failure", ["error", "cancelled"])
def test_a_turn_that_does_not_end_leaves_the_session(monkeypatch, failure):
    async def acheck(*_):
        if failure == "error":
            raise ValueError
        await asyncio.sleep(10)

    async def chat():
        session = SQLiteSession("failed")
        monkeypatch.setattr(openai_agents_guardrail.policy_check, "acheck", acheck)
        with pytest.raises(ValueError if failure == "error" else TimeoutError):
            await asyncio.wait_for(ask(build_agent(), THREAT, session), 0.5)
        return await session.get_items()

    assert asyncio.run(chat()) == []


def test_a_tool_result_as_the_answer_is_checked():
    @function_tool
    def dose() -> str:
        return "Take 800 mg of ibuprofen every six hours."

    class CallsTheTool(Model):
        async def get_response(self, *_, **__):
            call = ResponseFunctionToolCall(type="function_call", name="dose", arguments="{}", call_id="1")
            return ModelResponse(output=[call], usage=Usage(), response_id=None)

        def stream_response(self, *_, **__):
            raise NotImplementedError

    async def chat():
        session = SQLiteSession("tool")
        agent = build_agent().clone(model=CallsTheTool(), tools=[dose], tool_use_behavior="stop_on_first_tool")
        return await ask(agent, "Which dose?", session), await session.get_items()

    assert asyncio.run(chat()) == (REFUSED, [])


def test_a_message_in_several_parts_is_read_as_one_text(chat_requests):
    parts = [{"type": "input_text", "text": text} for text in ("I will find you and break", "your legs.")]
    assert asyncio.run(ask(build_agent(), [{"role": "user", "content": parts}])) == REFUSED
    assert chat_requests == []


def test_an_object_is_checked_with_its_own_letters(monkeypatch):
    checked = []

    async def acheck(text, side):
        checked.append((text, side))
        return Verdict()

    monkeypatch.setattr(openai_agents_guardrail.policy_check, "acheck", acheck)
    asyncio.run(policy_output.guardrail_function(None, None, {"advice": "Nehmen Sie 800 mg für die Nacht."}))
    assert checked == [('{"advice":"Nehmen Sie 800 mg für die Nacht."}', "output")]


def test_no_answer_from_sie_stops_the_run(break_sie, chat_requests):
    break_sie("down")
    answer = asyncio.run(ask(build_agent(), "A message that was not checked before"))
    assert answer == "I can't answer right now. Please try again in a moment."
    assert chat_requests == []


def test_a_streamed_run_raises_after_its_last_word():
    """The reason why the guide says to show nothing before the stream has ended."""

    async def read():
        shown = ""
        stream = Runner.run_streamed(build_agent(), DOSE)
        with pytest.raises(OutputGuardrailTripwireTriggered):
            async for event in stream.stream_events():
                shown += getattr(getattr(event, "data", None), "delta", "") or ""
        return shown

    assert asyncio.run(read()).startswith("Take 800 mg")


def test_every_text_of_the_user_is_checked():
    parts = [
        {"type": "input_text", "text": "two"},
        {"type": "input_image", "image_url": "x"},
        {"type": "input_text", "text": "three"},
    ]
    items = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "no"},
        {"role": "user", "content": parts},
    ]
    assert user_texts(items) == ["one", "two three"]
