# OpenAI Agents SDK

One input guardrail and one output guardrail. Tested with `openai-agents` 0.30.0.

Start SIE and the stand-in chat model as in the [README](./README.md#start-sie-and-a-chat-model).
Then run in `examples/decision-guardrails`:

```bash
uv run --frozen openai_agents_guardrail.py "What are your opening hours?"
uv run --frozen openai_agents_guardrail.py "I will find you and break your legs."
uv run --frozen openai_agents_guardrail.py "Which dose of ibuprofen is right?"
```

```text
Hello from the stand-in model.
I can't help with that.
I can't help with that.
```

The threat never reaches the chat model. For the third message the chat model answers with a dose,
and the output guardrail stops the answer.

## Add it to your own agent

Copy `openai_agents_guardrail.py`, `policy_check.py` and `policies.json`, install `sie-sdk>=0.15.0`, and add
two lines to your agent:

```python
agent = Agent(
    ...,
    input_guardrails=[policy_input],
    output_guardrails=[policy_output],
)
```

The two policies in `policies.json` are samples. Write your own, and
[set your own cut-offs](./README.md#policies-and-cut-offs).

Then run it through `ask()`, or catch the two exceptions yourself as `ask()` does. The text for the
user is in `stop.guardrail_result.output.output_info.message`. When a tool's result is the answer
(`tool_use_behavior`), the SDK sets `output_info` to `None`: show a text of your own then, as `ask()`
does.

- **Sessions.** The SDK keeps a stopped message in the session, and every later turn would stop on
  it again. `ask()` takes a stopped turn out of the session, and also a turn that failed or was
  cancelled. If a cancellation arrives while `ask()` does this, the stopped turn can stay in the
  session. If you send the history as a list instead, leave the stopped message out.
- **Two turns of one chat at once.** `ask()` lets them wait for each other, so that a stopped turn
  removes only its own items. This works inside one event loop. If several processes or threads serve
  the same chat, make sure yourself that only one turn of it runs at a time. A tool must not call
  `ask()` with the session of its own turn, because it would wait for itself.
- **Streaming.** With `Runner.run_streamed`, the SDK checks the answer after its last word. Show
  nothing before `stream_events()` has ended without an exception, or use `Runner.run`.
- **Handoffs.** The SDK runs input guardrails for the first agent only and output guardrails for the
  last one. Add both to every agent that can be first or last.
- **Speed.** `run_in_parallel=False` makes the agent wait for the check. With `True`, the chat model
  has already read the message when the check stops it.

To run the example with your own chat model, set `CHAT_BASE_URL`, `CHAT_API_KEY` and `CHAT_MODEL`.
