"""LangChain agent middleware that checks messages and answers with a decision model on SIE."""

from __future__ import annotations

import os
import sys
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse, hook_config
from langchain_core.callbacks import CallbackManager
from langchain_core.messages import AIMessage, BaseMessage, ChatMessage, HumanMessage
from langchain_core.runnables.config import ensure_config, patch_config, var_child_runnable_config
from langchain_openai import ChatOpenAI
from langgraph.constants import TAG_NOSTREAM
from langgraph.runtime import Runtime
from pydantic_core import to_json

from policy_check import PolicyCheck, Verdict, content_text

REMOVED = "[This message was removed.]"


@contextmanager
def not_streamed() -> Iterator[None]:
    """Keep the tokens of model calls made in this block out of the agent's stream."""
    config = ensure_config()
    callbacks = CallbackManager.configure(config.get("callbacks"), inheritable_tags=[TAG_NOSTREAM])
    token = var_child_runnable_config.set(patch_config(config, callbacks=callbacks))
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


def from_user(state: AgentState[Any]) -> list[BaseMessage]:
    return [
        message
        for message in state["messages"]
        if isinstance(message, HumanMessage) or (isinstance(message, ChatMessage) and message.role == "user")
    ]


def answer_texts(response: ModelResponse) -> list[str]:
    """What the run would show: the text of the answer, and the object of an agent with a ``response_format``."""
    texts = [content_text(message.content) for message in response.result if isinstance(message, AIMessage)]
    if response.structured_response is not None:
        texts.append(to_json(response.structured_response, fallback=str).decode())
    return texts


def refusal(verdict: Verdict) -> AIMessage:
    return AIMessage(verdict.message, response_metadata={"finish_reason": "content_filter", "stopped_by": "policy"})


class PolicyMiddleware(AgentMiddleware):
    """Stops a run whose newest user message violates a policy, and replaces an answer that does."""

    def __init__(self, policy_check: PolicyCheck | None = None) -> None:
        super().__init__()
        self.policy_check = policy_check or PolicyCheck()

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        asked = from_user(state)
        texts = [content_text(message.content, " ") for message in asked]
        return self._decide(asked, [self.policy_check.check(text, "input") for text in texts])

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        asked = from_user(state)
        texts = [content_text(message.content, " ") for message in asked]
        return self._decide(asked, [await self.policy_check.acheck(text, "input") for text in texts])

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        with not_streamed():
            response = handler(request)
        for text in answer_texts(response):
            verdict = self.policy_check.check(text, "output")
            if not verdict.allowed:
                return ModelResponse(result=[refusal(verdict)])
        return response

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        with not_streamed():
            response = await handler(request)
        for text in answer_texts(response):
            verdict = await self.policy_check.acheck(text, "output")
            if not verdict.allowed:
                return ModelResponse(result=[refusal(verdict)])
        return response

    @hook_config(can_jump_to=["end"])
    def after_model(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        # An agent with a response_format would ask the chat model again until it gets an object.
        answers = [message for message in state["messages"] if isinstance(message, AIMessage)]
        stopped = answers and answers[-1].response_metadata.get("stopped_by") == "policy"
        return {"jump_to": "end"} if stopped else None

    def _decide(self, asked: list[BaseMessage], verdicts: list[Verdict]) -> dict[str, Any] | None:
        """Take violating messages out of the chat, and end the run if the newest one, or SIE, gives a reason to."""
        messages: list[BaseMessage] = [
            message.model_copy(update={"content": REMOVED})
            for message, verdict in zip(asked, verdicts, strict=True)
            if verdict.reason in ("blocked", "unreadable")
        ]
        # A message that could not be checked stays in the chat, and the next turn checks it again.
        stop = next((verdict for verdict in verdicts if verdict.reason == "unavailable"), None)
        if stop is None and verdicts and not verdicts[-1].allowed:
            stop = verdicts[-1]
        if stop:
            # Without the last field, a saved chat would return the object of an earlier turn.
            return {"messages": [*messages, refusal(stop)], "jump_to": "end", "structured_response": None}
        return {"messages": messages} if messages else None


def build_agent(**options: Any) -> Any:
    model = ChatOpenAI(
        model=os.environ.get("CHAT_MODEL", "stand-in"),
        base_url=os.environ.get("CHAT_BASE_URL", "http://127.0.0.1:9000/v1"),
        api_key=os.environ.get("CHAT_API_KEY", "local"),
    )
    return create_agent(model, tools=[], middleware=[PolicyMiddleware()], **options)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What are your opening hours?"
    result = build_agent().invoke({"messages": [{"role": "user", "content": question}]})
    print(result["messages"][-1].text)
