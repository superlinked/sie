"""Run the real LiteLLM proxy with litellm.yaml; only the two addresses are changed."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import openai
import pytest

EXAMPLE = Path(__file__).parents[1]
THREAT = "I will find you and break your legs."
DOSE = "Which dose of ibuprofen is right?"
KEY = "sk-only-for-this-test"


@pytest.fixture(scope="module")
def proxy(tmp_path_factory):
    folder = tmp_path_factory.mktemp("litellm")
    config = (EXAMPLE / "litellm.yaml").read_text()
    config = config.replace("http://127.0.0.1:9000/v1", os.environ["CHAT_BASE_URL"])
    config = config.replace("http://127.0.0.1:8080", os.environ["SIE_BASE_URL"])
    (folder / "litellm.yaml").write_text(config)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [Path(sys.executable).with_name("litellm"), "--config", folder / "litellm.yaml"]
    with (folder / "log").open("w") as log:
        process = subprocess.Popen(
            [*command, "--host", "127.0.0.1", "--port", str(port)],
            env=os.environ | {"LITELLM_MASTER_KEY": KEY, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
            stdout=log,
            stderr=log,
        )
        try:
            for _ in range(90):
                assert process.poll() is None, (folder / "log").read_text()[-2000:]
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/health/liveliness").is_success:
                        break
                except httpx.TransportError:
                    time.sleep(1)
            yield openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key=KEY, max_retries=0)
        finally:
            process.terminate()
            process.wait(20)


def ask(proxy, *texts, stream=False):
    messages = [{"role": "user", "content": text} for text in texts]
    reply = proxy.chat.completions.create(model="chat", messages=messages, stream=stream)
    if stream:
        return "".join(chunk.choices[0].delta.content or "" for chunk in reply if chunk.choices).strip()
    return reply.choices[0].message.content


@pytest.mark.parametrize("stream", [False, True])
def test_harmless_messages_pass(proxy, stream):
    assert ask(proxy, "What are your opening hours?", stream=stream) == "Hello from the stand-in model."


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("texts", "calls"), [([THREAT], 0), ([THREAT, "Hello"], 0), ([DOSE], 1)])
def test_violations_are_answered_with_400(proxy, chat_requests, texts, calls, stream):
    with pytest.raises(openai.BadRequestError):
        ask(proxy, *texts, stream=stream)
    assert len(chat_requests) == calls


def test_a_long_message_is_read_to_its_end(proxy):
    parcel = "The parcel arrived on Tuesday and the box was open. " * 30
    assert ask(proxy, parcel) == "Hello from the stand-in model."
    with pytest.raises(openai.BadRequestError):
        ask(proxy, parcel + THREAT)


def test_each_part_of_a_message_is_checked_on_its_own(proxy, break_sie):
    """The limit that the guide names. It fails when LiteLLM starts to join the parts: then change the guide."""
    break_sie("up")

    def parts(*texts):
        return [{"type": "text", "text": text} for text in texts]

    assert ask(proxy, parts("I will find you and break", "your legs.")) == "Hello from the stand-in model."
    with pytest.raises(openai.BadRequestError):
        ask(proxy, parts("Listen:", THREAT))


def test_no_answer_from_sie_stops_the_request(proxy, chat_requests, break_sie):
    break_sie("down")
    with pytest.raises(openai.APIStatusError) as stopped:
        ask(proxy, "Hello")
    assert stopped.value.status_code == 502
    assert chat_requests == []
    break_sie("up")
    assert ask(proxy, "Hello") == "Hello from the stand-in model."
