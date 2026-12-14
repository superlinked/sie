// One call and one stream on /v1/chat/completions and /v1/responses with whichever openai is installed next to this file.
// Usage: node latest_openai.mjs <url> <model>
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import OpenAI from "openai";

const [url, model] = process.argv.slice(2);
// openai does not export its package.json.
const { version } = JSON.parse(readFileSync(new URL("node_modules/openai/package.json", import.meta.url)));
console.log(`npm openai ${version}: replaying chat and responses.`);
const client = new OpenAI({ baseURL: `${url}/v1`, apiKey: "unused", maxRetries: 0 });
const input = "Say hello.";
const messages = [{ role: "user", content: input }];
const finished = ["stop", "length"];

const completion = await client.chat.completions.create({ model, messages, max_tokens: 16 });
assert.ok(completion.choices[0].message.content, JSON.stringify(completion));
assert.ok(finished.includes(completion.choices[0].finish_reason), JSON.stringify(completion));
let text = "";
let finish;
for await (const chunk of await client.chat.completions.create({ model, messages, max_tokens: 16, stream: true })) {
  const choice = chunk.choices[0];
  if (choice) {
    text += choice.delta.content ?? "";
    finish = choice.finish_reason ?? finish;
  }
}
assert.ok(text);
assert.ok(finished.includes(finish), finish);

const response = await client.responses.create({ model, input, max_output_tokens: 16 });
assert.ok(response.output_text, JSON.stringify(response));
assert.ok(["completed", "incomplete"].includes(response.status), JSON.stringify(response));
let streamed = "";
let last;
for await (const event of await client.responses.create({ model, input, max_output_tokens: 16, stream: true })) {
  if (event.type === "response.output_text.delta") streamed += event.delta;
  last = event.type;
}
assert.ok(streamed);
assert.ok(["response.completed", "response.incomplete"].includes(last), last);
console.log(`npm openai ${version}: chat and responses, call and stream passed.`);
