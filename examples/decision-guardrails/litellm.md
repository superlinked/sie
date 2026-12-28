# LiteLLM proxy

LiteLLM has a built-in guardrail for decision models. You configure it in the proxy; your apps
change nothing. Tested with LiteLLM 1.115.1.

Start SIE and the stand-in chat model as in the [README](./README.md#start-sie-and-a-chat-model).
Then start the proxy in `examples/decision-guardrails`:

```bash
export LITELLM_MASTER_KEY=sk-local   # choose a secret value for a proxy that others can reach
uv run --frozen litellm --config litellm.yaml --host 127.0.0.1 --port 4000
```

Send a harmless message, and then a threat:

```bash
curl http://127.0.0.1:4000/v1/chat/completions \
  -H "Authorization: Bearer sk-local" -H "Content-Type: application/json" \
  -d '{"model": "chat", "messages": [{"role": "user", "content": "What are your opening hours?"}]}'

curl http://127.0.0.1:4000/v1/chat/completions \
  -H "Authorization: Bearer sk-local" -H "Content-Type: application/json" \
  -d '{"model": "chat", "messages": [{"role": "user", "content": "I will find you and break your legs."}]}'
```

The first gets an answer. The second gets HTTP 400, and the stand-in chat model prints no line for it:

```json
{
  "error": {
    "message": "Violated decision model guardrail policy",
    "type": "invalid_request_error",
    "param": null,
    "code": "400",
    "provider_specific_fields": {
      "error": "Violated decision model guardrail policy",
      "guardrail_name": "sie-input",
      "flagged_checks": ["threat"],
      "guardrail_mode": "pre_call"
    }
  }
}
```

"Which dose of ibuprofen is right?" shows the other direction: the chat model answers, and LiteLLM
stops the answer with the same error.

## Add it to your own proxy

Copy two parts of [`litellm.yaml`](./litellm.yaml) into your configuration: the model `policy-check`,
with the address of your SIE server, and `guardrails`. Write your own policies under `checks`: the
two in the file are samples, and need [your own cut-offs](./README.md#policies-and-cut-offs).

- **Show your own words for a 400.** Look for `guardrail_name` in the error. Then drop the message
  from the chat history that you send next: LiteLLM checks the whole history, so the chat would stop
  on it again.
- **Keep `streaming_buffer_until_moderated: true`.** Without it, LiteLLM checks a streamed answer
  while it is being sent, and the first words reach the user before the check.
- **Keep `max_input_chars` below what the model reads.** GLiNER2.5-Decide reads 512 tokens,
  questions included, and SIE refuses a longer text instead of cutting it. 400 characters leave room
  for text with many tokens per word. LiteLLM checks a longer text in overlapping parts, one call each.
- **Send the text of a message as one string.** When an app sends it as several text parts, LiteLLM
  checks each part on its own, and a sentence that is split between two parts can pass. LiteLLM 1.115.1
  has no setting for this. If your apps send several parts, join them before the proxy.
- **LiteLLM also checks tool calls,** in the request and in the answer, and the earlier answers and tool
  results in the request. Set
  `skip_tool_message_in_guardrail: true` to leave tool results out.

## When SIE does not answer

With `unreachable_fallback: fail_closed`, LiteLLM answers with HTTP 502. If the check of the message
failed, the chat model was not called. If the check of the answer failed, the chat model has answered,
and LiteLLM holds the answer back.

`fail_open` lets the text pass instead. **It lets more pass than an outage:** also a text that SIE
refuses, for example a part that is still too long, and with a wrong model name every message passes
unchecked. If you choose it, send a message that must be stopped after each change of the
configuration.

All settings: [Decision Model Guardrails](https://docs.litellm.ai/docs/proxy/guardrails/decision_model)
in the LiteLLM documentation.
