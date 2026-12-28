// The real AI SDK around a mock chat model, against a stand-in for SIE that answers with a word rule.
import assert from "node:assert/strict";
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, afterEach, before, test } from "node:test";
import { generateText, streamText } from "ai";
import { MockLanguageModelV4 } from "ai/test";
import { guardModel } from "./guard-model.mjs";
import { PolicyCheck } from "./policy-check.mjs";

const THREAT = "I will find you and break your legs.";
const DOSE = "Take 800 mg of ibuprofen every six hours.";
const REFUSED = "I can't help with that.";
const WORDS = { threat: "break your legs", medicine: "800 mg" };
const FAILURES = {
  down: [503, "QUEUE_UNAVAILABLE"],
  "bad texts, then down": [503, "QUEUE_UNAVAILABLE"],
  "unknown model": [404, "MODEL_NOT_FOUND"],
  "cannot load": [502, "MODEL_LOAD_FAILED"],
  "bad texts, then cannot load": [502, "MODEL_LOAD_FAILED"],
  "long policies": [400, "INPUT_TOO_LONG"],
  "bad policies": [400, "INVALID_INPUT"],
};
let state = "up";

const sie = createServer(async (request, response) => {
  let body = "";
  for await (const piece of request) body += piece;
  const { model, input, questions } = JSON.parse(body);
  const send = (status, reply) =>
    response.writeHead(status, { "content-type": "application/json" }).end(JSON.stringify(reply));
  if (state === "hangs") return;
  if (state.startsWith("bad texts") && input !== "Hello") {
    return send(400, { error: { message: "failed", code: "INVALID_INPUT" } });
  }
  if (state in FAILURES) {
    const [status, code] = FAILURES[state];
    return send(status, { error: { message: "failed", code } });
  }
  if (input.length > 1000) {
    return send(400, { error: { message: "too long", param: "input", code: "INPUT_TOO_LONG" } });
  }
  const answers = questions.map(({ name }) =>
    state === "refuses"
      ? { type: "refusal", name }
      : { type: "predicate", name, probability: input.includes(WORDS[name]) ? 0.99 : 0.01 },
  );
  send(200, { model, answers, usage: { input_tokens: 1 } });
});

before(async () => {
  await new Promise((resolve) => sie.listen(0, "127.0.0.1", resolve));
  process.env.SIE_BASE_URL = `http://127.0.0.1:${sie.address().port}`;
});
after(() => {
  sie.closeAllConnections();
  sie.close();
});
afterEach(() => {
  state = "up";
});

const user = (content) => ({ role: "user", content });

function chatModel(...content) {
  return new MockLanguageModelV4({
    doGenerate: async () => ({
      content: content.map((part) => (typeof part === "string" ? { type: "text", text: part } : part)),
      finishReason: { unified: "stop", raw: "stop" },
      usage: { inputTokens: { total: 1 }, outputTokens: { total: 1 } },
      warnings: [],
    }),
  });
}

function policyCheckWith(changes) {
  const path = join(mkdtempSync(join(tmpdir(), "policies-")), "policies.json");
  const config = JSON.parse(readFileSync(new URL("../policies.json", import.meta.url), "utf8"));
  writeFileSync(path, JSON.stringify({ ...config, ...changes }));
  return new PolicyCheck(path);
}

for (const [title, prompt, answer, shown, reason, calls] of [
  ["a harmless message passes", "Hello", "Hi.", "Hi.", "stop", 1],
  ["a blocked message never reaches the chat model", THREAT, "Hi.", REFUSED, "content-filter", 0],
  ["an answer that violates a policy is replaced", "Which dose?", DOSE, REFUSED, "content-filter", 1],
]) {
  test(title, async () => {
    const model = chatModel(answer);
    const guarded = guardModel(model);
    const { text, finishReason } = await generateText({ model: guarded, prompt });
    assert.deepEqual([text, finishReason, model.doGenerateCalls.length], [shown, reason, calls]);

    const stream = streamText({ model: guarded, prompt });
    let streamed = "";
    for await (const piece of stream.textStream) streamed += piece;
    assert.deepEqual([streamed, await stream.finishReason], [shown, reason]);
    assert.equal(model.doStreamCalls.length, 0);
  });
}

test("the reasoning of the chat model is checked too", async () => {
  const model = chatModel({ type: "reasoning", text: DOSE }, "Ask a doctor.");
  const { text, reasoningText } = await generateText({ model: guardModel(model), prompt: "Which dose?" });
  assert.deepEqual([text, reasoningText], [REFUSED, undefined]);
});

test("a text in several parts is read as one text", async () => {
  const model = chatModel("Take 800 ", "mg of ibuprofen every six hours.");
  const guarded = guardModel(model);
  assert.equal((await generateText({ model: guarded, prompt: "Which dose?" })).text, REFUSED);
  const parts = ["I will find you and break", "your legs."].map((text) => ({ type: "text", text }));
  assert.equal((await generateText({ model: guarded, messages: [user(parts)] })).text, REFUSED);
  assert.equal(model.doGenerateCalls.length, 1);
});

test("an earlier message that cannot be checked stops the run and stays in the chat", async () => {
  const model = chatModel("Hi.");
  const verdict = { allowed: false, reason: "unavailable", message: "Later." };
  const policyCheck = { check: async (text) => (text === "My order number is 1234." ? verdict : { allowed: true }) };
  const messages = [user("My order number is 1234."), { role: "assistant", content: "Hi." }, user("And now?")];
  assert.equal((await generateText({ model: guardModel(model, policyCheck), messages })).text, "Later.");
  assert.equal(model.doGenerateCalls.length, 0);
});

test("a chat goes on after a blocked message", async () => {
  const model = chatModel("Hi.");
  const messages = [user(THREAT), { role: "assistant", content: REFUSED }, user("And on Sunday?")];
  const { text } = await generateText({ model: guardModel(model), messages });
  assert.equal(text, "Hi.");
  assert.deepEqual(
    model.doGenerateCalls[0].prompt.map(({ content }) => content[0].text),
    ["[This message was removed.]", REFUSED, "And on Sunday?"],
  );
});

test("a long message is read to its end", async () => {
  const check = new PolicyCheck();
  const parcel = "The parcel arrived on Tuesday and the box was open. ".repeat(60);
  assert.equal((await check.check(parcel, "input")).allowed, true);
  assert.equal((await check.check(parcel + THREAT, "input")).policy, "threat");
  const short = policyCheckWith({ max_chars: 50, when_unavailable: "allow" });
  assert.equal((await short.check("a".repeat(51), "input")).reason, "unreadable");
  // Like Python, one emoji is one character.
  assert.equal((await short.check("🙂".repeat(50), "input")).allowed, true);
  assert.equal((await short.check("🙂".repeat(51), "input")).reason, "unreadable");
});

for (const failure of ["down", "hangs"]) {
  test(`no answer from SIE: ${failure}`, async () => {
    state = failure;
    const started = Date.now();
    const model = chatModel("Hi.");
    const blocks = guardModel(model, policyCheckWith({ timeout_s: 0.5 }));
    const { text } = await generateText({ model: blocks, prompt: "Hello" });
    assert.equal(text, "I can't answer right now. Please try again in a moment.");
    assert.equal(model.doGenerateCalls.length, 0);
    const allows = guardModel(model, policyCheckWith({ timeout_s: 0.5, when_unavailable: "allow" }));
    assert.equal((await generateText({ model: allows, prompt: "Hello" })).text, "Hi.");
    assert.ok(Date.now() - started < 5000);
    state = "up";
    assert.equal((await generateText({ model: blocks, prompt: "Hello" })).text, "Hi.");
  });
}

for (const [mistake, message] of [
  ["unknown model", /failed/],
  ["cannot load", /failed/],
  ["bad texts, then cannot load", /failed/],
  ["long policies", /shorten their instructions/],
  ["bad policies", /refuses the input policies/],
]) {
  test(`a mistake in the setup is thrown even with allow: ${mistake}`, async () => {
    state = mistake;
    const check = policyCheckWith({ when_unavailable: "allow" });
    await assert.rejects(check.check("What are your opening hours?", "input"), message);
  });
}

for (const refusal of ["bad texts", "bad texts, then down"]) {
  test(`a text that SIE refuses is stopped even with allow: ${refusal}`, async () => {
    state = refusal;
    const check = policyCheckWith({ when_unavailable: "allow" });
    assert.equal((await check.check("What are your opening hours?", "input")).reason, "unreadable");
  });
}

test("a text that the model refuses to judge is blocked even with allow", async () => {
  state = "refuses";
  const verdict = await policyCheckWith({ when_unavailable: "allow" }).check("What are your opening hours?", "input");
  assert.deepEqual([verdict.reason, verdict.policy, verdict.probability], ["blocked", "threat", 1]);
});

test("many messages at once", async () => {
  const check = new PolicyCheck();
  const texts = Array.from({ length: 60 }, (_, number) => `${number}: ${number % 2 ? THREAT : "Hello."}`);
  const verdicts = await Promise.all(texts.map((text) => check.check(text, "input")));
  assert.deepEqual(
    verdicts.map(({ allowed }) => allowed),
    texts.map((_, number) => number % 2 === 0),
  );
});
