"""One call and one stream on /v1/messages with whichever Python ``anthropic`` client is installed.

Runs in its own environment, so it imports nothing from this repository. Usage: ``latest_anthropic.py <url> <model>``.
"""

from __future__ import annotations

import sys

import anthropic

PROMPT = [{"role": "user", "content": "Say hello."}]


def main() -> None:
    url, model = sys.argv[1:3]
    # Printed first, so a failure still names the version that failed.
    print(f"Python anthropic {anthropic.__version__}: replaying a call and a stream.", flush=True)
    client = anthropic.Anthropic(base_url=url, api_key="unused", max_retries=0)
    message = client.messages.create(model=model, max_tokens=16, messages=PROMPT)
    assert message.stop_reason in ("end_turn", "max_tokens"), message
    assert message.content, message
    assert message.content[0].type == "text", message
    assert message.content[0].text, message
    with client.messages.stream(model=model, max_tokens=16, messages=PROMPT) as stream:
        streamed = "".join(stream.text_stream)
        final = stream.get_final_message()
    assert streamed, final
    assert final.stop_reason in ("end_turn", "max_tokens"), final
    print(f"Python anthropic {anthropic.__version__}: call and stream passed.")


if __name__ == "__main__":
    main()
