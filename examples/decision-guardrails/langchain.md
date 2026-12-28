# LangChain

One middleware for `create_agent`. Tested with `langchain` 1.7.1.

Start SIE and the stand-in chat model as in the [README](./README.md#start-sie-and-a-chat-model).
Then run in `examples/decision-guardrails`:

```bash
uv run --frozen langchain_guardrail.py "What are your opening hours?"
uv run --frozen langchain_guardrail.py "I will find you and break your legs."
uv run --frozen langchain_guardrail.py "Which dose of ibuprofen is right?"
```

```text
Hello from the stand-in model.
I can't help with that.
I can't help with that.
```

The threat never reaches the chat model. For the third message the chat model answers with a dose,
and the middleware replaces the answer.

## Add it to your own agent

Copy `langchain_guardrail.py`, `policy_check.py` and `policies.json`, install `sie-sdk>=0.15.0`, and add the
middleware:

```python
agent = create_agent(model, tools=tools, middleware=[PolicyMiddleware()])
```

The two policies in `policies.json` are samples. Write your own, and
[set your own cut-offs](./README.md#policies-and-cut-offs).

- **What your app gets.** A stopped run ends with a normal `AIMessage` that has the text for the
  user. Its `response_metadata["finish_reason"]` is `content_filter`.
- **Chat history.** The middleware replaces a stopped message with "[This message was removed.]", so
  the chat can go on. With a checkpointer the original text leaves the current state, but older
  checkpoints still have it. A message that SIE could not check stays, and the next turn checks it.
- **Streaming.** With `stream_mode="messages"`, an answer arrives in one piece after its check. The
  words of the chat model are not streamed before. Do not show the chat model's events of
  `astream_events` or of your own callbacks: they have the words before the check.
- **Objects.** With a `response_format`, the object is checked too. A stopped run ends with the text
  for the user as its last message, and `structured_response` is `None`.
- **Order.** Put `PolicyMiddleware` first in the list. It then runs before the other middleware, and
  around their model calls.

To run the example with your own chat model, set `CHAT_BASE_URL`, `CHAT_API_KEY` and `CHAT_MODEL`.
