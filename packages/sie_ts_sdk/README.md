# @superlinked/sie-sdk

Official TypeScript SDK for SIE (Search Inference Engine). Async-only,
built on native `fetch`, works in Node.js (>= 22) and the browser.

## Installation

```bash
npm install @superlinked/sie-sdk
```

## Creating a client

```typescript
import { SIEClient } from "@superlinked/sie-sdk";

// SIE Serverless (https://api.superlinked.com). Server-side only, see below.
const client = new SIEClient(); // reads SIE_API_KEY

// Local server. The sie-server images require a token from 0.14.0: pass it as
// apiKey, or set SIE_BASE_URL=http://localhost:8080 and SIE_API_KEY.
const local = new SIEClient("http://localhost:8080");

// Another SIE gateway: pass its URL and your API key
// (sent as a Bearer token). Server-side code only — see below.
const managed = new SIEClient("https://your-gateway.example.com", {
  apiKey: "YOUR_API_KEY",
});
```

The client takes its base URL from `baseUrl`, then `SIE_BASE_URL` (in
Node.js), then SIE Serverless when an API key is available (`apiKey`, or
`SIE_API_KEY` when `apiKey` is omitted), so
`new SIEClient(undefined, { apiKey })` also targets SIE Serverless. With none
of these it throws a `TypeError`; it does not assume a local server. Keys
issued for the EU region use `https://eu.api.superlinked.com`; set
`SIE_BASE_URL` to it. Set `SIE_BASE_URL` alongside a key for your own gateway
too, or `new SIEClient()` sends that key to SIE Serverless.

An omitted `apiKey` selects `SIE_API_KEY` only for a base URL with the same
origin as `SIE_BASE_URL`, or as SIE Serverless while `SIE_BASE_URL` is unset;
a client for any other URL, such as `http://localhost:8080`, does not pick it
up. An explicit value always wins; `apiKey: ""` sends no credential and does
not select SIE Serverless. A base URL must not hold a user name, a password, a
query or a fragment.

> **Warning:** only pass `apiKey` in server-side code. Shipping it in a
> browser bundle exposes the bearer key to anyone who loads the page.
> For browser apps, route requests through a backend proxy that holds
> the key.

> **Cold-start continuations:** non-streaming requests through a managed
> gateway may receive a bounded Modal result continuation. Consuming it safely
> requires a server-side Fetch runtime (Node.js >= 22) that exposes the status
> and `Location` of a `redirect: "manual"` response. Browser Fetch exposes an
> opaque redirect instead, so the SDK fails closed; route these browser calls
> through a backend proxy as well.

## Encoding

```typescript
// Single item — result.dense is a Float32Array
const result = await client.encode("BAAI/bge-m3", { text: "Hello world" });
console.log(result.dense?.length); // 1024

// Batch — results come back in input order
const results = await client.encode("BAAI/bge-m3", [
  { text: "First document" },
  { text: "Second document" },
]);
```

A result carries `truncated: true` when its text was longer than the model's
input window and was cut to fit. A missing field does not prove that the input
fit: some backends never set it, such as the Candle worker and embeddings served
through SGLang. A cut made only because of a shorter query limit, a lower
per-request limit, or an added prefix, template or instruction is not reported
either.

## Scoring (reranking)

```typescript
const scored = await client.score(
  "BAAI/bge-reranker-v2-m3",
  { text: "What is machine learning?" },
  [
    { id: "doc-1", text: "Machine learning is a subfield of AI." },
    { id: "doc-2", text: "Python is a programming language." },
  ],
);
// Sorted by relevance (rank 0 = most relevant)
console.log(scored.scores[0].itemId, scored.scores[0].score);
```

`encode` and `score` take runtime options as `adapterOptions`, which the
Python SDK names `options`: for example
`{ adapterOptions: { profile: "long_context" } }` selects a named model
profile. `score` also takes an `instruction`. Each `encode` result names the
`model` that served it.

## Extraction

```typescript
import { readFile } from "node:fs/promises";

// Entities for the labels you pass
const result = await client.extract(
  "urchade/gliner_multi-v2.1",
  { text: "Apple was founded by Steve Jobs." },
  { labels: ["person", "organization"] },
);
for (const entity of result.entities) {
  console.log(entity.label, entity.text, entity.score);
}

// No options for models that take none: OCR, document parsing, speech to text
const pngBytes = await readFile("page.png");
const page = await client.extract("lightonai/LightOnOCR-2-1B", { images: [pngBytes] });
console.log(page.entities[0]?.text); // the page as Markdown

// Typed decisions: questions go in outputSchema, answers come back in data
const decision = await client.extract(
  "fastino/GLiNER2.5-Decide",
  { text: "This is the third time I have explained the same missing refund." },
  {
    outputSchema: {
      handoff: { type: "noul", instructions: "Should a person take over?" },
    },
  },
);
console.log(decision.data?.handoff);
```

`labels`, `outputSchema` and `instruction` are all optional. `threshold` and
anything in `adapterOptions` are sent as runtime options (`params.options`),
where the Python SDK's `options` keyword argument puts them.

Images are bytes (`Uint8Array`, `ArrayBuffer`, `Blob`) or a base64 or `data:`
URL string. A string is never read as a file path, unlike in the Python SDK;
read the file and pass its bytes.

`encode()` also takes a `video` for models that accept one: the bytes of an
MP4/MOV, WebM/Matroska or AVI file as a `Uint8Array`, or `{ data, format }`.

The bytes are sent as they are. A server from 0.16.0 turns a phone photo
upright by its EXIF orientation tag, so bounding boxes refer to the photo as a
browser shows it. Vectors that an earlier server stored for a photo with a tag
from 2 to 8 describe it as the camera sensor saw it: encode those photos again.
Vectors of TIFF files, and of pictures without the tag or with tag 1, do not
change.

## Decisions

`client.decisions` calls `POST /v1/decisions`. A free-question model reads each
question's `instructions`; a model whose questions are fixed by its weights
answers its own labels and takes many texts in one request.

```typescript
const result = await client.decisions({
  model: "fastino/GLiNER2.5-Decide",
  input: "I was charged twice and need a refund.",
  questions: [
    { type: "predicate", name: "refund", instructions: "Is the customer asking for a refund?" },
  ],
});
console.log(result.answers[0]);

const batch = await client.decisions({
  model: "acme/policy-classifier",
  inputs: [{ input: "Buy cheap watches now!" }, { input: "See you at noon." }],
  questions: [{ type: "predicate", name: "spam" }],
});
for (const entry of batch.results) {
  // An input the model could not read has an error; the others are still answered.
  console.log(entry.error?.code ?? entry.answers?.[0]);
}
```

`batch.version` names the weights that answered, when the model has a versioned
scoring config. Retries follow `extract`. A reply that mixes two versions during
a rollout throws `ServerError` with code `MODEL_VERSION_CONFLICT`; send the
request again.

### Two-stage decisions

`cascadeDecisions` scores every input with a cheap first model and asks a second
model only about the inputs the first is unsure of. The first is trained for its
questions, for example a text classifier, and never sees `instructions`. The
second reads them, for example `Cloudflare/clef-flash`. For a model trained as a
LoRA adapter, pass `firstLoraAdapter` or `secondLoraAdapter`. Both stages are
`/v1/decisions` calls; nothing is configured on the server.

```typescript
import { cascadeDecisions } from "@superlinked/sie-sdk";

const { results, second } = await cascadeDecisions(client, {
  inputs: [{ input: "Buy cheap watches now!" }, { input: "See you at noon." }],
  questions: {
    spam: { band: [0.2, 0.8], instructions: "Is the message unsolicited advertising?" },
  },
  firstModel: "acme/policy-classifier",
  secondModel: "acme/rule-reader",
});
for (const result of results) {
  const spam = result.get("spam");
  console.log(spam?.stage, spam?.answer);
}
console.log(second.calls, second.inputTokens);
```

A first-stage probability inside `band`, both ends included, goes to the second
model, and so does an input the first model finds too long or declines. Choose
the band from first-stage scores of your own labelled data: it holds only for
the weights it was measured on, which `first.versions` names. A question without
`instructions` is never sent on. `stage` is `"none"`, with an `error`, when
neither model could answer. The second model gets one request per uncertain
input, up to `maxConcurrency` at once. Any other failure rejects and no partial
result is returned.

#### Decide by both scores

The second answer replaces the first unless the question has `combine`. Then
each model's log-odds are divided by their spread and added, and the input is
`flagged` when the sum is over a limit. `fitSecondLook` sets the spreads and
limits from both models' probabilities for the same earlier inputs, without
labels. A band of `[0, 1]` sends every input to both models and so collects them.
Collect one question at a time, because a model can score a question differently
beside others, and a question with `combine` is asked alone:

```typescript
import { SIEClient, cascadeDecisions, fitSecondLook } from "@superlinked/sie-sdk";

const models = { firstModel: "acme/policy-classifier", secondModel: "acme/rule-reader" };
const instructions = "Does the message threaten someone with violence?";

const earlier = await cascadeDecisions(client, {
  inputs: earlierInputs,
  questions: { threat: { band: [0, 1], instructions } },
  ...models,
});
// Leave out an input that one of the models could not score.
const scored = earlier.results.flatMap((result) => {
  const threat = result.get("threat");
  return threat?.firstProbability !== undefined && threat.answer?.type === "predicate"
    ? [{ first: threat.firstProbability, second: threat.answer.probability }]
    : [];
});
const look = fitSecondLook(
  scored.map(({ first }) => first),
  scored.map(({ second }) => second),
  { readShare: 0.08, flagShare: 0.01 },
);

const { results } = await cascadeDecisions(
  client,
  { inputs, questions: { threat: { instructions, ...look } }, ...models },
  {
    onSecondError: "first",
    secondClient: new SIEClient(url, { timeoutMs: 5_000, provisionTimeout: 5_000 }),
  },
);
for (const result of results) {
  const threat = result.get("threat");
  console.log(threat?.flagged, threat?.secondError);
}
```

The second model reads the inputs with the highest first scores, about
`readShare` of all, and those that are too long for the first model or that it
declines. An input below that is never flagged. About `flagShare` of all inputs
are flagged: leave the inputs that break the policy out of `earlierInputs`, and
it is the false-alarm rate. `look` is plain data that you can keep as JSON. Fit
it again when a model's weights or the kind of inputs change.

With `onSecondError: "first"` the first model's result stands when the second
model fails, is down or finds the input too long. `secondError` then holds the
reason, and with `combine` the first model's own limit decides `flagged`. A call
that the client refuses before sending it still throws. Give the second stage a
client with short time limits: by default a call waits up to 900 seconds for a
model that is not there. `provisionTimeout` limits the waits and retries, and
`timeoutMs` limits one attempt. That client can also point to another server.

[Decisions on your own GPU](https://github.com/superlinked/sie/tree/main/examples/decisions-one-gpu)
runs both stages with published models, from an empty machine.

## Generation

Text-only `generate` and `streamGenerate` prompts are raw continuation input:
the worker preserves them without rendering a chat template or applying
`enable_thinking` / `guardian_config`. Native requests with images render one
user turn. For chat, instruction-based structured output (`response_format`),
and guard checks, use `chatCompletions` or `streamChatCompletions` with messages
so the worker applies the served template settings. Operator settings take
precedence over request template kwargs.

```typescript
const reply = await client.chatCompletions({
  model: "Qwen/Qwen3-4B-Instruct-2507",
  messages: [{ role: "user", content: "Write a haiku about the sea." }],
  max_completion_tokens: 64,
});
console.log(reply.choices[0]?.message.content);
```

The chat request and response keep the wire's snake_case field names. The
Python SDK takes the same fields as keyword arguments after `model` and
`messages`.

`responses` and `streamResponses` take the OpenAI Responses shape and keep no
state: send the whole conversation in `input` every turn, including earlier
`output` items and the `function_call_output` or `custom_tool_call_output`
items that answer tool calls. Both take `instructions`, function and custom
`tools`, `tool_choice`, `reasoning` (`effort`), `text` (`format`), and base64
`data:` `input_image` parts. `streamResponses` yields typed events and throws
`SIEStreamError` on `response.failed`:

```typescript
for await (const event of client.streamResponses({
  model: "Qwen/Qwen3-4B-Instruct-2507",
  instructions: "Answer in English.",
  input: "Write a haiku about the sea.",
})) {
  if (event.type === "response.output_text.delta") process.stdout.write(event.delta);
}
```

Granite Guardian's shipped risk dimension is `harm`; requesting another
dimension in prompt text does not change it. Valid thresholded verdicts are
`Yes` (unsafe) and `No` (safe); missing or invalid verdicts fail with
`invalid_guard_verdict`. Never interpret an error or empty output as safe.
If the server can read the model's tokenizer, such a guard refuses a raw prompt
of plain text with `400 invalid_request`. Always send messages, or a prompt
already rendered with the model's chat template.
Reasoning remains private. A budget exhausted during reasoning returns an empty
answer whose finish reason is `"length"`, and chat usage reports the reasoning
share of `completion_tokens` as `completion_tokens_details.reasoning_tokens`
when the server knows it; a model that stops without usable output
fails with `empty_model_output`. Stop sequences apply to the answer, never to
the private reasoning: the answer ends before the first match with finish reason
`"stop"`, and usage counts every token the model generated. With `tool_choice`
`"none"` the model is not shown the tools.

```typescript
// Aggregated result
const gen = await client.generate(
  "Qwen/Qwen3-4B-Instruct-2507",
  "Write a haiku about the sea.",
  { maxNewTokens: 64, temperature: 0.7 },
);
console.log(gen.text, gen.finishReason, gen.usage);

// Streaming (SSE) — chunks as they arrive (Node.js example;
// process.stdout is not available in the browser)
for await (const chunk of client.streamGenerate(
  "Qwen/Qwen3-4B-Instruct-2507",
  "Write a haiku about the sea.",
  { maxNewTokens: 64 },
)) {
  process.stdout.write(chunk.text_delta);
  if (chunk.done && chunk.ttft_ms !== undefined) {
    console.log(`\nTTFT: ${chunk.ttft_ms}ms`);
  }
}
```

## Error handling

All errors extend `SIEError` and are exported from the package root.
Server-reported errors carry `.code` and `.statusCode`, plus
`.requestId` (the gateway `x-sie-request-id`) when the gateway included
one in the response — check it before using it. `RequestError`,
`ServerError`, `ProvisioningError`, `ModelLoadingError` and
`LoraLoadingError` also carry `.request`, the request metadata of the
error response when it carried any: for example `servedBy`,
`fallbackReason` and `fallbackError` on a local refusal that answers a
failed remote attempt. When a retry budget runs out, it describes the
last refusal.

```typescript
import {
  ModelLoadingError,
  RequestError,
  ResourceExhaustedError,
  ServerError,
  SIEStreamError,
} from "@superlinked/sie-sdk";

try {
  const res = await client.encode("BAAI/bge-m3", { text: "Hello" });
} catch (error) {
  if (error instanceof RequestError) {
    console.error(`Bad request (${error.code}):`, error.message);
  } else if (error instanceof ServerError) {
    const correlation = error.requestId ? ` [request ${error.requestId}]` : "";
    console.error(`Server error (${error.code})${correlation}:`, error.message);
  }
}
```

Retry semantics for transient `503` codes:

- `PROVISIONING` — the cluster is scaling capacity from zero. Retried
  automatically while `waitForCapacity: true` (the default); with
  `waitForCapacity: false` it throws `ProvisioningError` immediately.
- `MODEL_LOADING` — the worker is cold-loading the model. The SDK
  retries automatically until `provisionTimeout` (default 900000 ms),
  then throws `ModelLoadingError`; with `waitForCapacity: false` it
  throws at once.
- `LORA_LOADING` — the requested LoRA adapter is still loading. Retried
  a bounded number of times, then throws `LoraLoadingError`.
- `RESOURCE_EXHAUSTED` — server-side GPU OOM. Retried with bounded
  exponential backoff; throws `ResourceExhaustedError` (a `ServerError`
  subclass) when retries run out, or at once with `waitForCapacity: false`.

A stream treats `PROVISIONING`, `MODEL_LOADING` or `RESOURCE_EXHAUSTED` as its
first event like the same `503`. The error that is thrown for these three
carries the server's `Retry-After` as `retryAfter`, in milliseconds.

Admission rejections happen before any work is dispatched, so every
inference call retries them within `provisionTimeout`, honouring
`Retry-After` (delay seconds or an HTTP date; `estimate()` throws them
without retrying): `429 RATE_LIMIT`, `503 QUEUE_FULL`,
`503 BILLING_CAPACITY_UNAVAILABLE`, the gateway's queue backpressure, a
`503 QUEUE_UNAVAILABLE` that carries `Retry-After`, and a
`503 KEY_STATE_UNAVAILABLE` that carries `Retry-After`. Either code without
`Retry-After` is terminal. After a `Retry-After` below 0.1 s, such as `0` or a
date in the past, the SDK waits about 0.1 s. On SIE Cloud, `429 RATE_LIMIT`
means the API key or its account has reached its limit on requests in flight
or per second,
`503 BILLING_CAPACITY_UNAVAILABLE` means the gateway could not reserve
billing capacity for the request in time, and `503 KEY_STATE_UNAVAILABLE`
means the gateway has not yet decided whether the API key is valid, as on
the first request with a key created moments ago. None of them means the
credit balance ran out, and none is billed.
[`packages/wire-fixtures/retry_classification.json`](../wire-fixtures/retry_classification.json)
lists how each response is classified; the TypeScript and Python SDKs
both test against it.

An error that carries `X-Should-Retry: false` is never retried, whatever its
status, code or `Retry-After`. The SDK throws its typed error at once, as with
an exhausted retry budget.

`jobs.submit` and `batches.create` start new work each time the server
accepts them, so they retry only a `503 QUEUE_UNAVAILABLE` or
`503 KEY_STATE_UNAVAILABLE` that carries `Retry-After`: the gateway sends
that before it accepts anything. Retries start within one submit
timeout (`timeoutMs`, at least 120000 ms) of the first attempt, or within
`provisionTimeout` when that is shorter; then the refusal is thrown as a
`ServerError`. Any other error, including a `429`, a timeout and a lost
connection, is thrown at once. After a timeout or a lost connection, look for
the work with `jobs.list()` or `batches.list()` before submitting again.

SIE Cloud answers `403` when it will not serve a request through SIE
Relay, its partner capacity. The SDK throws `RelayUnavailableError`, a
`RequestError` subclass that carries the server's message, and never
retries it. Branch on `.code`:

- `THIRD_PARTY_SERVING_DISABLED` — serving through SIE Relay is disabled.
- `THIRD_PARTY_RUNTIME_UNLISTED` — the SIE Relay runtime that would serve
  the model is not listed.
- `THIRD_PARTY_REGION_UNAVAILABLE` — SIE Relay cannot serve the model in
  the API key's region. `.keyRegion` and `.deploymentRegion` name the
  regions when the response includes them.

Each attempt waits up to `timeoutMs` (default 180000 ms, longer than the
gateway's default 120 s request deadline) for a response. A timed-out
request is never retried, because the server may still be processing it.
`generate`, `chatCompletions` and `responses` accept a per-call
`timeoutMs`; set it to at least the model profile's `overall_timeout_s`
for long generations. Node's `fetch` itself ends a request after 300 s
without an answer, whatever `timeoutMs` is. For a longer generation use
streaming, or raise `headersTimeout` and `bodyTimeout` with undici's
`setGlobalDispatcher`.
Connection failures are classified by their cause: refused, unreachable
or reset connections are retried under `waitForCapacity`, while DNS name,
TLS and certificate failures fail immediately. Generation is retried only
after a refused connection, because then nothing was sent.

When a batch response carries fewer items than were sent, `encode`, `score`
and `extract` throw `IncompleteBatchError`. For `encode` and `extract` its
`results` holds the items that did come back (match them by `id`).
`missingIds` names the dropped items when every submitted item carried an
`id`.

Streaming calls throw `SIEStreamError` for mid-stream error chunks —
the HTTP connection was healthy but the worker or gateway emitted an
error envelope partway through. Branch on `error.code` (for example
`empty_model_output`, a terminal generation that produced no visible
text, or `MODEL_OUTPUT_PARSE_ERROR`, a strict grammar whose finished
output did not conform) and, when `error.requestId` is present, use it
to correlate with gateway logs. For a validated `RESOURCE_EXHAUSTED` terminal,
`error.retryAfter` carries the operator hint in milliseconds; its presence
does not make retrying generation safe after output has already arrived.

## License

Apache 2.0
