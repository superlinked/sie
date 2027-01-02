# SIE SDK

Python client SDK for the SIE inference server.

## Installation

```bash
pip install sie-sdk
```

## Quick Start

```python
from sie_sdk import SIEClient
from sie_sdk.types import Item

client = SIEClient("http://localhost:8080")

# Encode text. Results are TypedDicts — access fields by key.
result = client.encode("BAAI/bge-m3", Item(text="Hello world"))
print(result["dense"].shape)  # (1024,)

# Score items against a query with a reranker model.
# Scores come back sorted by relevance (rank 0 = most relevant).
scores = client.score(
    "BAAI/bge-reranker-v2-m3",
    query=Item(text="What is machine learning?"),
    items=[
        Item(id="doc-1", text="Machine learning is a subfield of AI."),
        Item(id="doc-2", text="Python is a programming language."),
    ],
)
for entry in scores["scores"]:
    print(entry["item_id"], entry["score"])
```

## Entities and relations

GLiNER models extract entity spans for the labels you pass. Joint
entity-relation models such as `knowledgator/gliner-relex-large-v1.0` also
return relations between those entities when you name relation types in
`options`:

```python
result = client.extract(
    "knowledgator/gliner-relex-large-v1.0",
    Item(text="Steve Jobs founded Apple in Cupertino."),
    labels=["person", "organization", "location"],
    options={"relation_labels": ["founded", "located in"], "relation_threshold": 0.7},
)
for relation in result["relations"]:
    print(relation["head"], relation["relation"], relation["tail"], relation["score"])
```

Without `relation_labels` these models return entities only. Relations are
scored among at most 100 entity candidates per item, taken in document order,
so a very long document may not get relations for its later entities; its
entities are still all returned. `threshold` and `relation_threshold` must be
between 0 and 1, and these models need a `threshold` of at least 0.1.

## Zero-shot classification

GLiClass models (`knowledgator/gliclass-*` and the `knowledgator/opir-*`
guardrail models) score text against labels passed with each request. Every
label comes back in `classifications`, sorted by score. By default the scores
form one distribution that sums to 1; `options={"classification_type":
"multi-label"}` scores each label independently instead. A request with a
single label is always scored independently: its score is the probability that
the label applies, not a distribution of one.

```python
ticket = Item(text="I was charged twice and support has not replied in three days.")

result = client.extract(
    "knowledgator/gliclass-instruct-large-v1.0",
    ticket,
    labels=["billing", "bug report", "feature request"],
    instruction="Classify the support ticket by its main topic.",
)
print(result["classifications"][0]["label"])  # billing
```

`instruction` is the model's task prompt; the `gliclass-instruct-*` and
`opir-*` models are trained to follow one. Few-shot examples go in
`options={"examples": [{"text": ..., "labels": [...]}]}`, with labels taken
from the request's label set. They can move scores a long way, so check them
on your own data. The model reads examples after the document, so a long
document can push them out of the model's window; send
`options={"overflow_policy": "truncate_text"}` to shorten the document instead.

To answer several questions in one call, pass named `label_groups` instead of
`labels`. `data` holds one answer per group:

```python
result = client.extract(
    "knowledgator/gliclass-instruct-large-v1.0",
    ticket,
    instruction="Triage the support ticket.",
    options={
        "label_groups": {
            "topic": ["billing", "bug report", "feature request"],
            "urgency": ["low", "medium", "high"],
            "needs_human": ["yes", "no"],
        }
    },
)
urgency = result["data"]["urgency"]
print(urgency["choice"], urgency["confidence"])  # e.g. medium 0.78
print(urgency["probabilities"])  # {"low": ..., "medium": ..., "high": ...}
```

By default the model reads each group as its own row: the document with only
that group's labels, plus the instruction and examples. A group then scores as
a request whose `labels` are that group's labels would. The rows of a call
share forward passes, so on a GPU, fp16 rounding can move a probability by a
few thousandths against the one-group request. Batching several items into one
call does the same. A call takes at most 32 groups on the GLiClass models,
which read a 1,024-token window (64 on a model configured with a 512-token
window). Every group reads the part of the document that fits in
the model's window again, so that part may span at most 64 characters per token
of the window: 65,536 characters on a 1,024-token model, 32,768 on a 512-token
one. With few groups the bound is 524,288 characters divided by the number of
groups, when that is larger. Prose fills a 512-token window in about 2,300
characters, and text laid out with long runs of spaces in about 20,000; a
1,024-token window takes about twice as much. Text
written without spaces between words is read whole, so the bound applies to
the whole document. A document over the bound comes back with an
`INPUT_TOO_LONG` error, and the other items still succeed.

`options={"group_encoding": "joint"}` reads all the groups in one row per item
instead: the document next to every group's labels, written as `group.label`.
That row costs less, but each group's scores then depend on the other groups'
labels. Single-label scores are still normalized within each group.

Each group answers `{"type": "choice", "choice", "probabilities",
"confidence"}`, where `confidence` is `1 - entropy / log(number of labels)`.
With `"classification_type": "multi-label"` a group answers `{"labels",
"probabilities"}`: every label scored independently, and `labels` lists those
at or above `options.threshold` (0.5 when no threshold is set).
`classifications` lists the same scores under `group.label` names. In a
grouped request, an example's labels may be written as `"urgency.high"` or as
`{"urgency": "high"}`. With separate rows, each row reads every example with
only that group's labels.

Usage counts the tokens of every row the model encodes: the document plus the
instruction and example texts sent with it. Label names are not counted. A
labels request or a joint call encodes one row per item. A call with separate
groups encodes one row per item and group, so it counts the document once per
group: three groups cost what three one-group requests cost. With an
instruction or examples, each row's count is capped at the model window minus
that row's label prompt, unless the document count alone is already higher.
An item whose document pushes the labels out of the window, in any of its rows,
comes back with an `INPUT_TOO_LONG` error in its `error` field and is not
billed. The other items still succeed. Models that read the labels before
the document count only the part of the document they read. Under the default
overflow policy, a row whose labels leave the document fewer than 8 tokens
fails its item the same way, instead of being scored with little or none of
the document; `truncate_text` and `error` accept a document cut to, or fitting
in, a smaller room. With `options={"overflow_policy": "error"}`, a document
that does not fit whole fails only its own item, the same way.

On a CUDA server, the operator can load the DeBERTa-based GLiClass models with
CUDA graphs, which cut the CPU time spent launching kernels. With `bucketed`
graphs, sequence lengths and batch sizes are padded to buckets, which moves
probabilities slightly, as batching requests together does. The DeBERTa-v3
models (`gliclass-small-v1.0`, `gliclass-base-v1.0`, `gliclass-large-v1.0`,
`gliclass-base-v3.0`, `gliclass-large-v3.0`, the base and large instruct models
and `opir-multitask-large-v1.0`) load with `bucketed` graphs by default: their
probabilities differed from eager execution by up to 0.019 in our tests, and a
top label changed only where eager's top two labels were closer than eager
execution's own batch-to-batch variation. Send
`options={"cuda_graphs": "off"}` to run a request eagerly; a request cannot
turn graphs on. See the server README for each model's measurements and the
memory graphs use.

## Typed decisions

Typed-decision models answer typed questions about each item and return a
probability for every option. The Laya models and the GLiNER2.5-Decide models
take the same question mapping as `output_schema`: `choice` (pick one of the
criteria), `noul` (yes or no), and `score` (an ordinal scale, index 0 first).
Answers come back in `data`, keyed by question id.

```python
result = client.extract(
    "fastino/GLiNER2.5-Decide",
    Item(text="This is the third time I have explained the same missing refund. Get me a person."),
    output_schema={
        "intent": {
            "type": "choice",
            "instructions": "What does the customer want?",
            "criteria": {"refund_request": "money back", "cancel": None, "complaint": "unhappy with service"},
        },
        "handoff": {"type": "noul", "instructions": "Should a person take over?"},
        "frustration": {"type": "score", "instructions": "How frustrated is the customer?",
                        "criteria": ["calm", "annoyed", "angry"]},
    },
)
answers = result["data"]
print(answers["intent"]["choice"], answers["intent"]["probabilities"])
# e.g. refund_request {'refund_request': 0.59, 'cancel': 0.07, 'complaint': 0.34}
print(answers["handoff"]["answer"], answers["handoff"]["noul"])  # True 0.99 (the probability of yes)
print(answers["frustration"]["score"])  # e.g. 1.13, the expected level from 0 to 2
```

`choice` and `score` answers carry `probabilities` and `confidence`
(`1 - entropy / log(number of options)`); a `noul` answer carries `noul`, the
probability of yes, `answer`, and `confidence` (`max(p, 1 - p)`). The
GLiNER2.5-Decide models also accept `options={"label_groups": {...}}` with
`"classification_type": "multi-label"` for independent per-label scores, and
plain `labels`, which return every label in `classifications`. They read all
of a call's questions in one row per item, so each question's probabilities
depend on the other questions sent with it.

### Decisions endpoint

`client.decisions` calls `POST /v1/decisions`, the OpenAI-compatible form of
the same questions. A free-question model reads each question's
`instructions`:

```python
result = client.decisions(
    "fastino/GLiNER2.5-Decide",
    "I was charged twice and need a refund.",
    questions=[{"type": "predicate", "name": "refund", "instructions": "Is the customer asking for a refund?"}],
)
print(result["answers"][0]["probability"])
```

A model whose questions are fixed by its weights answers its own labels. It
takes many texts in one request, and `questions` may be omitted to ask every
label:

```python
batch = client.decisions(
    "acme/policy-classifier",
    inputs=[{"input": "Buy cheap watches now!"}, {"input": "See you at noon."}],
    questions=[{"type": "predicate", "name": "spam"}],
    lora_adapter="policy-v2",  # optional: a LoRA the model declares
)
for entry in batch["results"]:
    if "error" in entry:
        print(entry["error"]["code"])  # e.g. INPUT_TOO_LONG; the other inputs are still answered
    else:
        print(entry["answers"][0])
```

`batch["version"]` names the weights that answered, when the model has a
versioned scoring config. Scoring is idempotent, so capacity, model-loading
and LoRA-loading replies are retried as for `extract`. A reply that mixes two
versions during a rollout raises `ServerError` with code
`MODEL_VERSION_CONFLICT`; send the request again.

### Two-stage decisions

`cascade_decisions` scores every input with a cheap first model and asks a second
model only about the inputs the first is unsure of. The first is trained for its
questions, for example a text classifier, and never sees `instructions`. The
second reads them, for example `Cloudflare/clef-flash`. For a model trained as a
LoRA adapter, pass `first_lora_adapter` or `second_lora_adapter`. Both stages are
`/v1/decisions` calls; nothing is configured on the server.

```python
from sie_sdk.cascade import cascade_decisions

outcome = cascade_decisions(
    client,
    [{"input": "Buy cheap watches now!"}, {"input": "See you at noon."}],
    questions={"spam": {"band": (0.2, 0.8), "instructions": "Is the message unsolicited advertising?"}},
    first_model="acme/policy-classifier",
    second_model="acme/rule-reader",
)
for result in outcome["results"]:
    print(result["spam"]["stage"], result["spam"].get("answer"))
print(outcome["second"]["calls"], outcome["second"]["input_tokens"])
```

A first-stage probability inside `band`, both ends included, goes to the second
model, and so does an input the first model finds too long or declines. Choose
the band from first-stage scores of your own labelled data: it holds only for
the weights it was measured on, which `outcome["first"]["versions"]` names. A
question without `instructions` is never sent on. `stage` is `"none"`, with an
`error`, when neither model could answer. The second model gets one request per
uncertain input, up to `max_concurrency` at once. Any other failure is raised
and no partial result is returned. `cascade_decisions_async` takes an
`SIEAsyncClient`.

#### Decide by both scores

The second answer replaces the first unless the question has `combine`. Then
each model's log-odds are divided by their spread and added, and the input is
`flagged` when the sum is over a limit. `fit_second_look` sets the spreads and
limits from both models' probabilities for the same earlier inputs, without
labels. A band of `(0, 1)` sends every input to both models and so collects them.
Collect one question at a time, because a model can score a question differently
beside others, and a question with `combine` is asked alone:

```python
from sie_sdk import SIEClient
from sie_sdk.cascade import cascade_decisions, fit_second_look

models = {"first_model": "acme/policy-classifier", "second_model": "acme/rule-reader"}
rule = "Does the message threaten someone with violence?"

earlier = cascade_decisions(
    client, earlier_inputs, questions={"threat": {"band": (0, 1), "instructions": rule}}, **models
)
# Leave out an input that one of the models could not score.
scored = [
    (threat["first_probability"], threat["answer"]["probability"])
    for threat in (result["threat"] for result in earlier["results"])
    if "first_probability" in threat and "probability" in threat.get("answer", {})
]
first, second = zip(*scored)
look = fit_second_look(first, second, read_share=0.08, flag_share=0.01)

outcome = cascade_decisions(
    client,
    inputs,
    questions={"threat": {"instructions": rule, **look}},
    on_second_error="first",
    second_client=SIEClient(url, timeout_s=5),
    second_options={"provision_timeout_s": 5},
    **models,
)
for result in outcome["results"]:
    print(result["threat"].get("flagged"), result["threat"].get("second_error"))
```

The second model reads the inputs with the highest first scores, about
`read_share` of all, and those that are too long for the first model or that it
declines. An input below that is never flagged. About `flag_share` of all inputs
are flagged: leave the inputs that break the policy out of `earlier_inputs`, and
it is the false-alarm rate. `look` is plain data that you can keep as JSON. Fit
it again when a model's weights or the kind of inputs change.

With `on_second_error="first"` the first model's result stands when the second
model fails, is down or finds the input too long. `second_error` then holds the
reason, and with `combine` the first model's own limit decides `flagged`. A call
that the client refuses before sending it still raises. Give the second stage
short time limits: by default a call waits up to 900 seconds for a model that is
not there. `provision_timeout_s` limits the waits and retries. The `timeout_s`
of `second_client` limits how long an attempt waits for the headers and then for
the body, so a call normally ends within about `provision_timeout_s` plus twice
`timeout_s`. That client can also point to another server.

[Decisions on your own GPU](https://github.com/superlinked/sie/tree/main/examples/decisions-one-gpu)
runs both stages with published models, from an empty machine.

## Images

An image is a file path, a PIL image, a `uint8` NumPy array, or the bytes of a
JPEG, PNG, GIF, WebP, BMP or TIFF file.

A phone stores a photo as its sensor sees it and writes into the file how to
turn it (the EXIF orientation tag). From 0.16.0 a model sees such a photo
upright: the SDK turns paths and PIL images, and a server from 0.16.0 turns
bytes. Bounding boxes refer to the upright photo, which
`PIL.ImageOps.exif_transpose` also gives you. A NumPy array has no tag and is
sent as it is. PIL keeps the tag on a picture that `rotate` or `transpose`
turned, so turn a photo with `exif_transpose`, or not at all.

Vectors that an earlier version stored for a photo with a tag from 2 to 8
describe the photo as the sensor saw it. Encode those photos again. Vectors of
TIFF files, and of pictures without the tag or with tag 1, do not change.
[The upgrade notes](https://github.com/superlinked/sie/blob/main/COMPATIBILITY.md#photos-with-an-orientation-tag-are-turned-upright)
say how to find the photos.

## Generation prompts and guard verdicts

`generate` and `stream_generate` treat text-only prompts as raw continuation
input. They do not render a chat template, including model settings such as
`enable_thinking` or `guardian_config`. Already-rendered prompts stay unchanged.
Native requests with images render the prompt and images as one user turn.

Use `chat_completions` or `stream_chat_completions` with messages for chat,
instruction-based structured output (`response_format`), and guard checks:

```python
answer = client.chat_completions(
    "Qwen/Qwen3-4B-Instruct-2507",
    [{"role": "user", "content": "Write a haiku about the sea."}],
    max_completion_tokens=64,
)
print(answer["choices"][0]["message"]["content"])
```

`responses` and `stream_responses` take the OpenAI Responses shape and keep
no state: send the whole conversation in `input` every turn, including earlier
`output` items and the `function_call_output` or `custom_tool_call_output`
items that answer tool calls. Both take `instructions`, function and custom
`tools`, `tool_choice`, `reasoning` (`effort`), `text` (`format`), and base64
`data:` `input_image` parts. `stream_responses` yields typed events and raises
`ServerError` on `response.failed`:

```python
for event in client.stream_responses(
    "Qwen/Qwen3-4B-Instruct-2507",
    "Write a haiku about the sea.",
    instructions="Answer in English.",
):
    if event["type"] == "response.output_text.delta":
        print(event["delta"], end="")
```

Requests that constrain decoding with a grammar (`response_format` with a
`json_schema` or `json_object` type, the Responses `text.format`, or a native
`grammar`) default to greedy decoding: temperature, `presence_penalty`, and
`frequency_penalty` are 0 unless the request sets them. The model profile's
sampling recipe still applies to every other request. Some profiles ship a
chat recipe (Qwen3.8 uses temperature 0.7 and presence penalty 1.5) that makes
extracted values change between identical calls; set `temperature` explicitly
to sample a constrained request.

A grammar backend can accept a JSON Schema keyword without enforcing it while
the model writes. XGrammar and Outlines do not reliably enforce `uniqueItems`,
`not`, `contains`, `dependentRequired`, or a `oneOf` whose branches overlap;
Outlines also ignores `minimum` and `maximum`. Set `strict: true` on the
`json_schema` to check the finished output against the whole schema: a
violation then fails with `MODEL_OUTPUT_PARSE_ERROR` instead of returning an
answer that breaks the schema.

The worker renders the selected model's template and applies served template
settings with operator configuration taking precedence over request kwargs.
Granite Guardian's shipped risk dimension is `harm`; prose requesting a
different dimension does not change that setting. Its configured threshold
produces `Yes` (unsafe) or `No` (safe). A missing or invalid verdict returns
`invalid_guard_verdict`; never treat an error or an empty response as safe.
If the server can read the model's tokenizer, such a guard refuses a raw prompt
of plain text with `400 invalid_request`. Always send messages, or a prompt
already rendered with the model's chat template.
Private reasoning is hidden on both input surfaces. If it consumes the entire
generation budget, the answer is empty with `finish_reason` `"length"`; raise
`max_tokens` to leave room for the answer. Chat usage reports how much of the
budget went to reasoning as `usage.completion_tokens_details.reasoning_tokens`
whenever the server knows the count, whether or not the request set
`include_reasoning`; the count is part of `completion_tokens`. A tool call the budget cuts short is
dropped the same way: the choice ends with `finish_reason` `"length"` and
carries only the calls that completed. A model that stops without usable
output fails with `empty_model_output`. Stop sequences apply to the answer,
never to the private reasoning: the answer ends before the first match with
`finish_reason` `"stop"`, and usage counts every token the model generated.
With `tool_choice` `"none"` the model is not shown the tools.

## Connecting to SIE Serverless or a managed gateway

The examples above target a local server. A native `sie-server serve` needs no
key. The `sie-server` images require a token from 0.14.0: pass it as `api_key`,
or set `SIE_BASE_URL=http://localhost:8080` and `SIE_API_KEY`.

Given an API key and no base URL,
the client connects to SIE Serverless at `https://api.superlinked.com`:

```python
from sie_sdk import SIEClient

client = SIEClient()  # reads SIE_API_KEY
```

`SIEClient(api_key="sk-sie-...")` does the same with an explicit key. Keys
issued for the EU region use `https://eu.api.superlinked.com`; set
`SIE_BASE_URL` to it. Set `SIE_BASE_URL` alongside a key for your own gateway
too, or `SIEClient()` sends that key to SIE Serverless. For another SIE
gateway, pass its URL as `base_url` and your API key (sent as a Bearer token):

```python
client = SIEClient(
    "https://your-gateway.example.com",
    api_key="YOUR_API_KEY",
)
```

The client takes its base URL from `base_url`, then `SIE_BASE_URL`, then SIE
Serverless when an API key is available (`api_key`, or `SIE_API_KEY` when
`api_key` is omitted). With none of these it raises `ValueError`; it does not
assume a local server, so pass `"http://localhost:8080"` or set `SIE_BASE_URL`
for one. When `api_key` is omitted, the client selects `SIE_API_KEY` only for a
base URL with the same origin as `SIE_BASE_URL`, or as SIE Serverless while
`SIE_BASE_URL` is unset; a client for any other URL, such as
`http://localhost:8080`, does not pick it up. Set both variables to let code
and integrations that construct a client without credentials use a gateway
with token auth. An explicit argument always wins; `api_key=""` sends no
credential and does not select SIE Serverless.

Both clients read the proxy variables `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`
and `NO_PROXY`. Set them before you create a client and leave them as they are:
`SIEAsyncClient` reads them once, `SIEClient` for each new connection. Add the
plain host name of a gateway that the proxy cannot reach to `NO_PROXY`. For a
SOCKS proxy, `SIEClient` needs `httpx[socks]`. `SIEAsyncClient` cannot use one:
it logs a warning and connects directly. `watch()` always connects directly.

## Encode timing evidence

Both Python clients preserve optional response-body timing in `result["timing"]`.
Queue gateways instead publish timing headers; successful `encode()` results
expose valid values separately in `result["gateway_timing"]`:

| Field | Response header | Meaning |
| --- | --- | --- |
| `publish_ms` | `x-queue-publish-time` | Gateway publish-operation duration |
| `result_wait_ms` | `x-queue-wait-time` | Gateway wait for published results |
| `worker_queue_ms_max` | `x-queue-time` | Largest worker-reported work-item age at result |
| `worker_inference_ms_max` | `x-inference-time` | Largest reported worker inference duration |
| `worker_tokenization_ms_max` | `x-tokenization-time` | Largest reported tokenization duration |
| `worker_postprocessing_ms_max` | `x-postprocessing-time` | Largest reported postprocessing duration |
| `worker_payload_fetch_ms_max` | `x-payload-fetch-time` | Largest reported payload-fetch duration |

All values are milliseconds from the terminal response only, not sums across
retries or continuation requests. Missing or malformed fields are omitted; if
none are valid, `gateway_timing` is absent. Existing body timing is unchanged.
Queue gateways round headers to one decimal place. Worker maxima include only
reported values from successful items, which can be partial coverage. Each
maximum can come from a different item; do not add them as a request breakdown.
Worker queue timing is measured from publication to result and can include
loading and execution; it is not a separate pre-inference wait interval and can
be affected by clock skew.
Queue/inference zero can also be the gateway's fallback for missing worker
measurements, so it does not prove zero work. These fields exclude portions of
the complete gateway/client round trip; the SDK does not synthesize `total_ms`,
and subtracting them from client latency does not isolate network latency.
Direct Python servers can emit the worker-named headers for their own stage
timings without publish/wait headers. Those values are preserved too; header
presence alone does not identify the serving path.

## Video

For a model that accepts video, `encode()` takes a file path or the encoded bytes
of an MP4/MOV, WebM/Matroska or AVI file:

```python
result = client.encode("Qwen/Qwen3-VL-Embedding-2B", Item(video="clip.mp4"))
```

## Truncated encode inputs

An `encode()` result carries `truncated: True` when its text was longer than the
model's input window and was cut to fit. A missing key does not prove that the
input fit: some backends never set it, such as the Candle worker and embeddings
served through SGLang. A cut made only because of a shorter query limit, a lower
per-request limit, or an added prefix, template or instruction is not reported
either.

## Encode trace correlation

Both Python clients accept an optional `traceparent` keyword on `encode()`:

```python
result = client.encode(
    "BAAI/bge-m3",
    {"text": "Hello world"},
    traceparent="00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
)
```

Supply a valid [W3C version-00 trace context](https://www.w3.org/TR/trace-context/#traceparent-header)
from your tracer, using a distinct parent span for each logical call. The SDK
validates the fixed-length lowercase format and nonzero trace/span IDs before
I/O. It neither creates spans nor changes sampling flags. This value is sent
unchanged on retry POSTs and bounded same-origin continuation GETs; it therefore
identifies a logical call, not a unique HTTP attempt or a complete attempt count.

The option retains the pooled client and overrides constructor `traceparent`
only for this call. Inherited `tracestate` is omitted for the override; other
headers and origin restrictions are unchanged. No shared client headers are
mutated, so concurrent calls can supply independent contexts. With `None` (the
default), constructor tracing headers and existing request behavior are unchanged.
This option applies only to `encode()`, not its ancillary pool-management calls.

## Generation execution evidence

`SIEClient.last_model_revision` retains the `X-SIE-Model-Revision` response
header from the latest call in the current thread. `SIEAsyncClient.last_model_revision`
does the same for the latest call awaited in the current task. On buffered gateway
responses, this is the lowercase 64-hex executed bundle/config SHA-256 when
worker evidence matches the routing snapshot. It is distinct from a catalog
weights revision such as a 40-hex Hugging Face commit.

Gateway SSE responses omit that header: headers are sent before terminal
execution evidence is available. Fully consuming `stream_generate()` leaves
`last_model_revision` as `None`. A successful terminal `GenerateChunk` may
instead carry `execution_identity_sha256` and `execution_binding_sha256` as
an optional complete pair of lowercase 64-hex SHA-256 digests. Both Python
clients preserve those fields. Older or self-hosted deployments may omit
both; absence is compatible, but cannot prove which deployment executed.
The terminal digests are distinct from the weights revision and config hash.

## Object storage and model caches

Install the `storage` extra to use `s3://`, `gs://`, `abfs(s)://`, or native
Alibaba `oss://` model/cache paths:

```bash
pip install 'sie-sdk[storage]'
```

Alibaba OSS always uses region-scoped Signature V4. Set `SIE_OSS_REGION` to
the bucket's region (for example, `eu-central-1`). Set
`SIE_OSS_USE_INTERNAL_ENDPOINT=true` only inside the matching Alibaba Cloud
network; the SDK derives the HTTPS endpoint and does not accept endpoint URLs
from storage paths.

On ACK, RRSA supplies `ALIBABA_CLOUD_ROLE_ARN`,
`ALIBABA_CLOUD_OIDC_PROVIDER_ARN`, and `ALIBABA_CLOUD_OIDC_TOKEN_FILE`. The SDK
requires all three together and refreshes short-lived credentials through the
Alibaba Credentials client. Local operators can use that client's standard
credential sources instead. Never place credentials, queries, or fragments in
an `oss://` URL.

`oss://` is supported for model discovery, cache population, and object copies.
It is deliberately not a mutable `sie-config` epoch store because OSS
PutObject cannot provide the required non-empty ETag compare-and-swap contract;
use local/PVC, S3, GCS, or Azure storage for that store.

`sie_sdk.cache.ensure_model_cached()` checks the local cache, then the cluster
cache, then downloads from the Hugging Face Hub. Hub downloads skip the files
matched by `HF_IGNORE_PATTERNS` (README and docs files, ONNX exports, training
checkpoints). Pass `ignore_patterns=[...]` to replace that list exactly as
given; `[]` downloads every file. Like `allow_patterns`, it filters Hub
downloads only.

## Error handling

Server-reported errors are raised as typed exceptions from
`sie_sdk.client.errors`; all inherit from `SIEError`, and errors that
carry a server response expose `.code` and `.status_code`. `RequestError`,
`ServerError`, `ProvisioningError`, `ModelLoadingError` and
`LoraLoadingError` also expose `.request`, the request metadata of the
error response when it carried any: for example `served_by`,
`fallback_reason` and `fallback_error` on a local refusal that answers a
failed remote attempt. When a retry budget runs out, it describes the
last refusal. Invalid client-side arguments (for example, a bad
`base_url_headers` value) raise ordinary Python exceptions such as
`ValueError`.

Several `503` codes are transient and retried automatically (see the
next section for the `RESOURCE_EXHAUSTED` budget):

- `PROVISIONING` — the cluster is scaling capacity from zero. Retry is
  governed by `wait_for_capacity`: retried under `provision_timeout_s`
  when `True` (the default); surfaces immediately as
  `ProvisioningError` when `False`.
- `MODEL_LOADING` — the worker accepted the request and is cold-loading
  the target model. Retried until `provision_timeout_s` when
  `wait_for_capacity` is `True`; raises `ModelLoadingError` if the budget
  is exhausted, and at once when `wait_for_capacity` is `False`.
  `ModelLoadingError` is not a `ProvisioningError`, so a caller that passes
  `wait_for_capacity=False` and catches `ProvisioningError` must catch
  `ModelLoadingError` too. Its `retry_after` holds the server's hint.
- `LORA_LOADING` — the requested LoRA adapter is still loading. Retried
  a bounded number of times within `provision_timeout_s`; raises
  `LoraLoadingError` when the retry budget is exhausted.
- `RESOURCE_EXHAUSTED` — the server ran out of GPU memory and exhausted
  its internal recovery. Retried with bounded backoff when
  `wait_for_capacity` is `True`; raises `ResourceExhaustedError` when
  retries run out, and at once when `wait_for_capacity` is `False`. Pass
  `max_oom_retries=0` to disable these retries and fail fast.

For both codes, every call follows one rule. A wait longer than the rest of
`provision_timeout_s` is cut to fit, and one final attempt follows it. When
50 ms or less of the budget is left, the SDK raises instead. Every attempt
after a capacity wait, the final one included, runs with the client's own
timeouts, however much of the budget is left. After any capacity wait, a
result the server redirects the next attempt to is fetched with GET, never
by sending the request again, even once the budget is spent. Those fetches
use the call's read timeout (`read_timeout_s`, else the client's) and stop
one read timeout after the later of the first redirect and the end of the
budget. The server sends that redirect about 150 s after it receives the
request, before the default read timeout, so the result still has a full read
timeout to arrive, and further redirects do not move the deadline. The time a call runs past `provision_timeout_s` is
then bounded by about the connect timeout and two read timeouts. The final
attempt waits for a concurrency slot (`max_concurrency`) or a pooled
connection (`max_connections`) only within the connect timeout, and is not
sent if none frees. Its answer then has one read timeout, counted from the
later of the end of the budget and the end of those waits. In the sync
client its body also has one read timeout after its headers arrive. An
earlier attempt's answer has until the end of the budget or, if the call
sets a longer `read_timeout_s`, for that time after the request is sent. In
the sync client its body has until the later of the end of the budget and
one read timeout after its headers arrive. In the async client an
earlier attempt also waits for a concurrency slot without a limit. These
limits cover the whole response, so a server that sends it a little at a
time cannot keep it open indefinitely. The sync client checks them as each
piece of the body arrives, so a read already under way can end up to one
read timeout late. Uploads, headers and interim `1xx` responses are limited
only per write or per read, not by these limits. If the deadline runs out,
between fetches or during one, the SDK raises `ProvisioningError`. That
includes a fetch whose headers arrive before the deadline but whose body
ends after it, so a large `encode` or `extract` result can be lost. A result
fetched this way answers a request the server accepted. For `generate`,
`responses` and `chat_completions` an error in it is raised and the request
is never sent again. `encode`, `score` and `extract` are idempotent, so
their usual retry rules apply to it.

Admission rejections happen before any work is dispatched, so every
inference call retries them within `provision_timeout_s`, honouring
`Retry-After` (`estimate()` raises them without retrying):
`429 RATE_LIMIT`, `503 QUEUE_FULL`, `503 BILLING_CAPACITY_UNAVAILABLE`,
the gateway's queue backpressure, a `503 QUEUE_UNAVAILABLE` that
carries `Retry-After`, and a `503 KEY_STATE_UNAVAILABLE` that carries
`Retry-After`. Either code without `Retry-After` is terminal. After a
`Retry-After` below 0.1 s, such as `0` or a date in the past, the SDK
waits about 0.1 s. On SIE Cloud, `429 RATE_LIMIT` means the API key or its
account has reached its limit on requests in flight or per second,
`503 BILLING_CAPACITY_UNAVAILABLE` means the gateway could not reserve
billing capacity for the request in time, and
`503 KEY_STATE_UNAVAILABLE` means the gateway has not yet decided whether
the API key is valid, as on the first request with a key created moments
ago. None of them means the credit balance ran out, and none is billed.
[`packages/wire-fixtures/retry_classification.json`](../wire-fixtures/retry_classification.json)
lists how each response is classified; the Python and TypeScript SDKs
both test against it.

An error that carries `X-Should-Retry: false` is never retried, whatever its
status, code or `Retry-After`. The SDK raises its typed error at once, as with
an exhausted retry budget. Reads are not affected: waiting for a job, its results
or capacity still asks again.

`jobs.submit` and `batches.create` start new work each time the server
accepts them, so they retry only a `503 QUEUE_UNAVAILABLE` or
`503 KEY_STATE_UNAVAILABLE` that carries `Retry-After`: the gateway sends
that before it accepts anything. Retries start within one submit
timeout (the read timeout, at least 120 s) of the first attempt; then the
refusal is raised as a `ServerError`. Any other error, including a
`429`, a timeout and a lost connection, is raised at once. After a timeout
or a lost connection, look for the work with `jobs.list()` or
`batches.list()` before submitting again.

SIE Cloud answers `403` when it will not serve a request through SIE
Relay, its partner capacity. The SDK raises `RelayUnavailableError`, a
`RequestError` subclass that carries the server's message, and never
retries it. Branch on `.code`:

- `THIRD_PARTY_SERVING_DISABLED` — serving through SIE Relay is disabled.
- `THIRD_PARTY_RUNTIME_UNLISTED` — the SIE Relay runtime that would serve
  the model is not listed.
- `THIRD_PARTY_REGION_UNAVAILABLE` — SIE Relay cannot serve the model in
  the API key's region. `.key_region` and `.deployment_region` name the
  regions when the response includes them.

### Timeouts

Each attempt has a connect timeout (`connect_timeout_s`, default 10 s)
and a read timeout (`read_timeout_s`, default 180 s). The read timeout is
longer than the gateway's default 120 s request deadline. It is also longer
than the 150 s after which the server answers a request still running with a
redirect to its result, so the client is still waiting when that redirect
arrives. A read timeout of 150 s or less can give up just before it.
`timeout_s` sets both at once. A connection that cannot be established is retried under
`wait_for_capacity`. A read timeout is never retried, because the server
may still be processing the request. Buffered `generate`,
`chat_completions` and `responses` accept a per-call `read_timeout_s`;
set it to at least the model profile's `overall_timeout_s` for long
generations.

### Partial batches

When a batch response carries fewer items than were sent, `encode`, `score`
and `extract` raise `IncompleteBatchError`. Its `results` attribute holds the
items that did come back (match them by `id`, scores by `item_id`), and
`missing_ids` names the dropped items when every submitted item carried an
`id`.

Two generation-specific errors are terminal and never retried:

- `empty_model_output` — the generation stopped but produced no visible
  output text (for example, the model emitted only private reasoning).
  Tokens were genuinely consumed, so the request is not re-run. A
  budget that runs out during reasoning is not this error: the answer
  is empty with `finish_reason` `"length"`, and neither is a stop
  sequence, which ends only the visible answer. Surfaces as `ServerError` with
  `code == "empty_model_output"`; on streaming calls it is raised
  mid-stream with the gateway request id attached for correlation.
- `MODEL_OUTPUT_PARSE_ERROR` — a strict grammar (`grammar.strict` or
  `response_format.json_schema.strict` set to `true`) was not satisfied:
  the finished output of a `json_schema` grammar did not parse or
  validate, or a `regex` grammar did not match the whole output. The
  message names the failing JSON path and keyword. Streaming calls have
  already received the text deltas when the error arrives on the
  terminal event. Truncated (`length`) completions are returned
  unverified, and `strict: true` on an `ebnf` grammar is rejected with
  `400 unsupported_field`.

## Handling resource exhaustion

The SDK automatically retries requests that the server signals as
transient — model still loading, scale-from-zero in progress, or **GPU
memory pressure (`RESOURCE_EXHAUSTED`)**. You don't have to write
retry logic for these.

### What happens by default

When the server's GPU runs out of memory mid-request, the worker first
attempts an internal recovery (clear cache → evict an idle sibling
model → recursively halve the batch). If that succeeds you get a normal
200 response — slightly slower than usual.

If recovery is exhausted, the server returns `503 RESOURCE_EXHAUSTED`
with a `Retry-After: 5` header. The SDK then retries with bounded
exponential backoff (5s → 10s → 20s, capped at 30s, max 3 attempts).
The first retry logs at WARNING so you can see it at default log
levels:

```text
WARNING sie_sdk.client.sync: Server resource exhausted, retrying in 5.0s (attempt 1/3, elapsed: 0.4s, timeout: 900.0s)
```

If all retries are exhausted, the SDK raises
`sie_sdk.client.errors.ResourceExhaustedError` (a subclass of
`ServerError`).

### Tuning the behaviour

| Parameter | Default | Effect |
|--|--|--|
| `max_oom_retries=N` | `3` | Cap on auto-retries. Pass `0` to fail fast. |
| `provision_timeout_s=T` | `900` (15 min) | Total wall-clock budget. OOM retries are clamped to the remaining budget, followed by one final attempt — you'll never sleep past your timeout. |
| `wait_for_capacity=False` | `True` | Raise `ResourceExhaustedError` on the first `RESOURCE_EXHAUSTED`, without waiting. |

### Examples

**Default (resilient) — recommended for most callers:**

```python
result = client.encode("BAAI/bge-m3", Item(text="Hello"))
# Auto-retries on RESOURCE_EXHAUSTED. May take up to ~35s extra
# if recovery + retries are needed.
```

**Fail-fast (CI tests, latency-critical hot paths):**

```python
from sie_sdk.client.errors import ResourceExhaustedError

try:
    result = client.encode(
        "BAAI/bge-m3",
        Item(text="Hello"),
        max_oom_retries=0,  # No retries; surface failure immediately
    )
except ResourceExhaustedError:
    # Server is under memory pressure — fall back to a smaller model,
    # batch later, or surface to the user.
    ...
```

**Tight wall-clock budget:**

```python
result = client.encode(
    "BAAI/bge-m3",
    Item(text="Hello"),
    provision_timeout_s=10.0,  # Total budget; OOM retries clamped to it
)
```

### What you'll see in your logs

| Server state | Client outcome | Log level |
|--|--|--|
| GPU OK | 200, normal latency | (none) |
| OOM, server-side recovery succeeds | 200, +1-3s latency | (none) |
| OOM, SDK retries succeed | 200, +5-35s latency | WARNING on 1st retry |
| OOM, SDK retries exhausted | `ResourceExhaustedError` | WARNING + traceback |

If you see frequent `Server resource exhausted, retrying...` warnings,
your cluster's GPU pool is undersized for the workload. Talk to the
operator running SIE — they have observability and tuning knobs
(`SIE_OOM_RECOVERY__*`) that aren't visible from the SDK side.

## License

Apache 2.0
