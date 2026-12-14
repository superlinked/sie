// One call and one stream on /v1/messages with whichever @anthropic-ai/sdk is installed next to this file.
// Usage: node latest_anthropic.mjs <url> <model>
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import Anthropic from "@anthropic-ai/sdk";

const [url, model] = process.argv.slice(2);
const { version } = createRequire(import.meta.url)("@anthropic-ai/sdk/package.json");
// Printed first, so a failure still names the version that failed.
console.log(`npm @anthropic-ai/sdk ${version}: replaying a call and a stream.`);
const client = new Anthropic({ baseURL: url, apiKey: "unused", maxRetries: 0 });
const request = { model, max_tokens: 16, messages: [{ role: "user", content: "Say hello." }] };

const message = await client.messages.create(request);
assert.ok(["end_turn", "max_tokens"].includes(message.stop_reason), JSON.stringify(message));
assert.equal(message.content[0]?.type, "text");
assert.ok(message.content[0].text);

let streamed = "";
const stream = client.messages.stream(request).on("text", (text) => {
  streamed += text;
});
const final = await stream.finalMessage();
assert.ok(streamed);
assert.ok(["end_turn", "max_tokens"].includes(final.stop_reason), JSON.stringify(final));
console.log(`npm @anthropic-ai/sdk ${version}: call and stream passed.`);
