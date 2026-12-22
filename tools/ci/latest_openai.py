"""One call and one stream on /v1/chat/completions and /v1/responses with whichever Python ``openai`` is installed.

Runs in its own environment, so it imports nothing from this repository. Usage: ``latest_openai.py <url> <model>``.
"""

from __future__ import annotations

import sys

import openai

PROMPT = "Say hello."
FINISHED = ("stop", "length")
ENDED = ("completed", "incomplete")


def main() -> None:
    url, model = sys.argv[1:3]
    print(f"Python openai {openai.__version__}: replaying chat and responses.", flush=True)
    client = openai.OpenAI(base_url=f"{url}/v1", api_key="unused", max_retries=0)
    messages = [{"role": "user", "content": PROMPT}]

    completion = client.chat.completions.create(model=model, messages=messages, max_tokens=16)
    assert completion.choices[0].message.content, completion
    assert completion.choices[0].finish_reason in FINISHED, completion
    chunks = list(client.chat.completions.create(model=model, messages=messages, max_tokens=16, stream=True))
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices), chunks
    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices][-1] in FINISHED, chunks

    response = client.responses.create(model=model, input=PROMPT, max_output_tokens=16)
    assert response.output_text, response
    assert response.status in ENDED, response
    events = list(client.responses.create(model=model, input=PROMPT, max_output_tokens=16, stream=True))
    assert "".join(event.delta for event in events if event.type == "response.output_text.delta"), events
    assert events[-1].type in ("response.completed", "response.incomplete"), events
    print(f"Python openai {openai.__version__}: chat and responses, call and stream passed.")


if __name__ == "__main__":
    main()
