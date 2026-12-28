# Vercel AI SDK

One function around your language model. Tested with `ai` 7.1.20 and Node.js 26.

Start SIE and the stand-in chat model as in the [README](./README.md#start-sie-and-a-chat-model).
Then run in `examples/decision-guardrails/js`:

```bash
npm ci
node chat.mjs "What are your opening hours?"
node chat.mjs "I will find you and break your legs."
node chat.mjs "Which dose of ibuprofen is right?"
```

```text
Hello from the stand-in model.
(stop)
I can't help with that.
(content-filter)
I can't help with that.
(content-filter)
```

The threat never reaches the chat model. For the third message the chat model answers with a dose,
and the check replaces the answer.

## Add it to your own app

Copy `guard-model.mjs`, `policy-check.mjs` and `policies.json` (change its path in
`policy-check.mjs`), install `@superlinked/sie-sdk` 0.15.0 or later, and wrap your model:

```js
const model = guardModel(openai("your-model"));
```

The two policies in `policies.json` are samples. Write your own, and
[set your own cut-offs](./README.md#policies-and-cut-offs).

Use `model` with `generateText`, `streamText`, agents and `useChat` routes as before. Keep it on
your server: the browser must not call SIE itself.

- **What your app gets.** A stopped message or answer becomes a normal answer with the text for the
  user, and `finishReason` is `content-filter`.
- **Chat history.** `useChat` sends the whole chat with every turn. The chat model gets
  "[This message was removed.]" in place of an earlier message that was stopped, so the chat can go on.
- **Streaming.** `streamText` works, but an answer arrives in one piece after its check.
- **Objects.** With `Output.object`, a stopped message or answer has no object, and the AI SDK throws
  `NoObjectGeneratedError`. Its `text` is the text for the user.

To run the example with your own chat model, set `CHAT_BASE_URL`, `CHAT_API_KEY` and `CHAT_MODEL`.
