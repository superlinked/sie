# Compatibility Policy

> Last Updated: 2026-03-17

## Upgrading to 0.16.0

Everything on this list changed after 0.15.0. The parts you do not use need no
action.

### Photos with an orientation tag are turned upright

**What changed.** A phone stores a photo as its sensor sees it, and writes into
the file how to turn it (the EXIF orientation tag). The server and the Python SDK
now apply this tag. Before, they ignored it. So such a photo gets other vectors,
scores, texts and answers than before, and its bounding boxes refer to the
upright photo. TIFF files, and pictures without the tag or with tag 1, give the
same results as before.

**Why.** Models saw many phone photos lying on their side or upside down.

**Are you affected?** Only if you send pictures that have this tag. Photos
straight from a phone or camera often do, and many apps and websites remove it.
This script prints the files in a folder that are turned from 0.16.0, and the
files that it cannot read. It does not follow links to other folders and skips
folders that you may not read; run it once for each folder.

```python
from pathlib import Path

from PIL import Image

for path in Path("photos").rglob("*"):
    try:
        if path.is_dir():
            continue
        with Image.open(path) as image:
            image.load()
            if image.format != "TIFF" and image.getexif().get(274, 1) in range(2, 9):
                print(path)
    except Exception as error:
        print(f"{path} could not be read: {error}")
```

You need the files for this: the stored vectors do not show it.

**How to migrate.**

- Upgrade the server and the Python SDK together, also where `sie-mcp` or a
  framework integration brings the SDK. The SDK sends a path or a PIL image
  without its tag, so only an SDK from 0.16.0 turns it. Only a server from 0.16.0
  turns bytes, which is also what the TypeScript SDK and plain HTTP requests
  send. If a model runs on a remote `sie` upstream, upgrade that server too:
  except in chat, it gets the bytes as they are.
- When all workers run 0.16.0, encode the photos that the script prints again.
  Their old vectors describe the photo as the sensor saw it, and match the new
  vectors of the same photo less well. All other vectors stay valid.
- If you draw bounding boxes on such a photo, turn it first, for example with
  `PIL.ImageOps.exif_transpose`. If you turned the boxes yourself, stop doing so.
- If you already turn your photos with `exif_transpose`, nothing changes. PIL's
  `rotate` and `transpose` leave the tag on the picture, so it would be turned a
  second time: use `exif_transpose` instead.

### Changed answers

- **Pictures that cannot be decoded.** When the server decodes a picture for
  `encode`, `score` or `extract`, a damaged one gets `400` with the code
  `INVALID_INPUT` in every format, and so does one with too many pixels. Before,
  some of them got `500`. The SDKs raise `RequestError` instead of `ServerError`.
  Docling models still report the error in the item.
- **Plain text to a guard model.** This concerns a guard with a threshold that
  SGLang serves, such as `ibm-granite/granite-guardian-3.0-2b`. It judges a
  conversation, so plain text in `generate` or `/v1/completions` gets `400` with
  the code `invalid_request`. Before, it usually got `500` with
  `invalid_guard_verdict`. If the server cannot read the model's tokenizer, it
  does not check this. Send the text as a message to `/v1/chat/completions`.
- **Calls to a tool that you did not declare.** This concerns chat models that
  run on a remote upstream, and requests with tools whose `tool_choice` is
  `"auto"` or absent. A call to a function that is not among these tools reaches
  your code. Before, the whole answer failed. Compare the name with your own
  tools before you run anything.
- **A LoRA that the profile does not declare.** Without a gateway, the server
  refuses it with the code `INVALID_REQUEST`, as the gateway does. Before, the
  code was `INVALID_INPUT`. The status is `400` as before.

## Upgrading to 0.15.0

0.15.0 is a **breaking minor change** for some users of the server, the Helm
chart, `sie-mcp`, `sie-config`, the SDKs and the framework integrations. The
parts you do not use need no action. Everything on this list changed after
0.14.1.

### Helm chart: a worker is ready only when its sidecar is

**What changed.** `workers.common.workerSidecar.probes.enabled` is `true` by
default. Up to 0.14.1 it was `false`.

**Why.** A new worker counted as ready before its sidecar could take requests.
A rolling update then stopped the next worker too early, and requests got `503`
with the code `PROVISIONING`.

**How to migrate.** Upgrade with `--reset-then-reuse-values` (Helm 3.14 or
later), or give your values with `-f`. With `--reuse-values`, Helm keeps the
`false` of 0.14.1: set the value to `true` then, and also if you had set it to
`false` yourself. Expect three effects: the workers restart once at the upgrade,
a rolling update takes longer per worker, and a new worker is ready later while
`sie-config` does not answer. To count a worker as ready without its sidecar
again, set:

```yaml
workers:
  common:
    workerSidecar:
      probes:
        enabled: false
```

### `sie-mcp`: `SIE_MCP_PUBLIC_URL` must be an origin

**What changed.** `sie-mcp` refuses to start when `SIE_MCP_PUBLIC_URL` is not of
the form `scheme://host[:port]`, for example with a path, or without `http://` or
`https://`.

**Why.** It started before, but its OAuth metadata named addresses that do not
exist.

**How to migrate.** Give only the origin. With the Helm chart, do the same in
`mcpEdge.publicUrl`:

```bash
export SIE_MCP_PUBLIC_URL='https://mcp.example.com/mcp'  # up to 0.14.1
export SIE_MCP_PUBLIC_URL='https://mcp.example.com'      # from 0.15.0
```

### `sie-config`: a store that cannot be read is an error

**What changed.** This concerns a `sie-config` with a store
(`SIE_CONFIG_STORE_DIR`). At the start it reads the epoch. With
`SIE_CONFIG_RESTORE=true`, which the Helm chart sets together with a store, it
also reads all models and aliases. It does not start when the store refuses to
give one of them. Later, a request that needs such a part gets `503` with the
code `store_unavailable` or `aliases_unavailable`, and its change is not
accepted. A model file with damaged content is only skipped, with a message in
the log.

**Why.** It went on as if the store were empty before, so the stored models were
missing without an error.

**How to migrate.** Check before the upgrade that `sie-config` can read every
file in its store. A start with `SIE_CONFIG_RESTORE=true` reads them all: look
for skipped models in its log. For a store on S3, the role needs `s3:ListBucket`
on the bucket: without it, S3 answers `403` instead of `404` for an object that
does not exist.

### Python and TypeScript SDKs

| Surface | Up to 0.14.1 | From 0.15.0 | What to do |
| --- | --- | --- | --- |
| `score()`, both SDKs | Returns the scores it got when some are missing | Raises `IncompleteBatchError` | Catch it. In Python, `error.results` holds the scores that came back |
| `SIEAsyncClient` (Python) | Ignores `HTTP_PROXY`, `HTTPS_PROXY` and `ALL_PROXY` | Uses them, except for a SOCKS proxy and in `watch()` | Add every host that is reached directly to `NO_PROXY`: the gateway, and the storage that holds job results |
| Greyscale images with 16 or 32 bits per pixel, as a Pillow image or a file (Python) | Sent with cut-off values, often nearly white or black | Refused | Scale the pixels to 0-255 and convert the image to 8 bits per channel first |
| `S3Backend.exists()` (Python) | Returns `False` when S3 refuses the request | Raises the error | Give the role `s3:GetObject` and `s3:ListBucket` |
| Default timeout (TypeScript) | 150 seconds | 180 seconds, for the whole answer. For a stream, only until it opens | Set `timeoutMs` to keep another limit |
| `waitForCapacity: false` (TypeScript) | Waits while a model loads or the server has no free memory | Fails at once | Catch `ModelLoadingError` and `ResourceExhaustedError`, or set `true`, which also waits for a machine to start |
| A lost connection (TypeScript) | Raises a `TypeError` in some calls | Raises `SIEConnectionError`. `encode()`, `score()` and `extract()` try again first | Catch `SIEError` or `SIEConnectionError` instead of `TypeError` |
| `watch()` (TypeScript) | Ends without an error when the connection is lost | Raises `SIEConnectionError` | Call `watch()` again after this error, and also when the loop ends without one |
| `generate()`, `chatCompletions()`, `responses()` and their streams, when the server refuses the connection (TypeScript, in Node.js) | Raise `SIEConnectionError` at once | Try again for up to 15 minutes first | Set `waitForCapacity: false`, or a shorter `provisionTimeout` |
| `wait_for_capacity()` and `waitForCapacity()`, when the gateway refuses the request | Try again until the time is over, then raise `ProvisioningError` | Raise `RequestError` at once, for example for a wrong key or a `404` | Catch `RequestError` too |
| `createPool()` after a timeout or a lost connection (TypeScript) | Raises `PoolError` | Raises `SIEConnectionError` | Catch both, or `SIEError` |
| `getPool()` and `deletePool()` (TypeScript) | Return `null` and `false` for any failure. `deletePool()` returns `true` for a pool that does not exist | Raise the failure. `null` and `false` mean that the pool does not exist | Catch the error, and check the result of `deletePool()` |

**Why.** Each of these hid a wrong or missing result, or made the two SDKs or
clients behave differently.

### Framework integrations

| Package | What changed | What to do |
| --- | --- | --- |
| `sie-llamaindex` | `SIEEmbedding` and `SIEMultiModalEmbedding` refuse an argument they do not know, such as `model`. Before, they ignored it and used the default model. In 0.15.0 only, this check also refuses the `class_name` in the output of `model_dump()` | Use `model_name`. Embed the documents again that you stored with `model=`, unless it named the default model. In 0.15.0, copy an embedding with `from_dict(e.to_dict())` instead of `model_dump()` |
| `sie-haystack` | Pipelines are saved with their address and model. The sparse text embedder returns Haystack's `SparseEmbedding` instead of a `dict` | Build a saved pipeline again and save it: the old file holds the default address and model. Declare `SparseEmbedding` in your own component that takes the output. `["indices"]` and `["values"]` still work; call `.to_dict()` where your code needs a real `dict` |
| `sie-chroma` | The sparse function returns Chroma's `SparseVector` instead of a `dict`. A new collection keeps its model: code that imports `sie_chroma` can open it without the function | Read `indices` and `values` instead of the keys and values of the `dict`. Do not open a collection that this version created with an older `sie-chroma`. Keep passing the function when you open a collection that an older version created: it has no stored one |
| `sie-lancedb` | With the dense function `sie`, a search text is encoded as a query, no longer as a document, so results can change. LanceDB repeats a failed call 2 times instead of 7 | Stored vectors stay valid. For another number, give `max_retries` to `create()` for a new table. For searches in an existing table, set `table.embedding_functions["vector"].function.max_retries` each time you open it (`vector` is the name of the vector column). `add()` to that table keeps the number that is stored with it, or 2 |
| `@superlinked/sie-llamaindex` | A search text is encoded as a query, no longer as a document, so results can change | Stored vectors stay valid |
| All packages with a reranker | With the 0.15.0 SDK, reranking raises `IncompleteBatchError` when a score is missing. Before, the document was left out or ranked last | Catch it where you rerank |

Some packages need a newer host library: `haystack-ai` 2.0.1, `lancedb` 0.27.0,
`langchain-core` 0.3.0 and `qdrant-client` 1.12.0 for the Python packages, and
`apache-arrow` 17 for `@superlinked/sie-lancedb`. `sie-cognee` needs `openai`
below 3.

**Why.** The packages used the wrong model without an error, encoded a search
text as a document, or did not work with some versions of the libraries they
extend.

### Other changes to check

- **Missing input behind the gateway.** A request whose items lack the text,
  image or audio that the model needs gets `400` with the code `INVALID_INPUT`.
  Before, it got `500` with `inference_error` in `details`. The SDKs raise
  `RequestError` instead of `ServerError`. When many such requests arrive at
  once, some can still get `500`.
- **`pattern` in a JSON schema.** This concerns JSON schema answers of the models
  that SGLang serves with XGrammar. A `pattern` without `^` and `$` now matches a
  part of the text, as JSON Schema defines it. Before, the whole text had to
  match. Write `^[0-9]{3}$` to limit the whole text.
- **Text limits in strict tools.** With XGrammar, `minLength` and `maxLength` in
  the arguments of a strict tool are checked only when the answer is complete. A
  call that breaks them ends with the code `MODEL_OUTPUT_PARSE_ERROR`.
- **Grammars for `Qwen/Qwen3.5-4B`.** Behind the gateway, the model now runs
  grammars on XGrammar. A lookahead such as `(?=...)` is refused in a `pattern`
  and in a `regex` grammar. `(?i)` and `(?P<name>...)` are refused in a `regex`
  grammar: write `[Yy][Ee][Ss]` instead of `(?i)yes`, and `(...)` instead of
  `(?P<name>...)`.
- **Requests to `sie-config`.** A model config that gives the same key twice gets
  `422`. Before, the last one counted. A model ID gets `400` when it contains
  `__`, or is longer than 236 characters with each `/` counted twice.
  `GET /v1/configs/models/{id}` returns the whole model as it is served. For a
  built-in model that you extended, it returned only your part before.
- **Answers of `sie-mcp`.** A structured answer that was cut off at its token
  limit is an error now: raise `max_output_tokens`. VL-OCR reads all pages of a
  TIFF, and refuses a file with more than 100 pages or 500 million pixels in all.
  Before, it read only the first page. The package needs `mcp` 1.29.0 or later.
- **BGE v1.5 models with `:candle` in the name.** All of them except
  `BAAI/bge-small-en-v1.5` have a fixed revision now, so a Rust worker downloads
  them once more. For a worker without internet access, load the model once on a
  Rust worker with access and take over its cache. The Rust worker does not find
  a download that `hf download --revision` made with a full commit hash.
- **Your own Whisper or Granite Speech model.** The server sets
  `DISABLE_SAFETENSORS_CONVERSION=true` at the start. With transformers 5, such a
  model without a pinned revision and without a safetensors file can fail to
  load. Use a revision with a safetensors file, or set the variable to `false`.

### Announced for a later release: `sie-config` refuses what it now warns about

From 0.17.0, `sie-config` will refuse

- to start without a token when other machines can reach it, unless
  `SIE_AUTH_MODE=none` is set,
- to start when token variables are set but all of them are empty,
- to start with `SIE_AUTH_MODE=token` or `static` and no token,
- to start with a value of `SIE_AUTH_MODE` that it does not know, and
- a new or changed model that no worker can load.

0.15.0 only warns. A warning at the start contains "From 0.17.0". The answer to a
write contains `model_incomplete`.

To prepare, set `SIE_ADMIN_TOKEN`, and `SIE_CONFIG_READ_TOKEN` for callers that
only read. The Helm chart sets both by default. Without the chart, configure the
callers first, because `sie-config` answers a request without a token with `401`
as soon as it has one:

- Clients that write send the admin token.
- Clients that only read send the read token.
- Gateways and worker sidecars get the read token as `SIE_CONFIG_SERVICE_TOKEN`.

Outside production you can listen on `127.0.0.1` instead when no other machine
needs `sie-config`. With `SIE_ENV` or `SIE_DEPLOYMENT_ENV` set to `prod` or
`production`, it already answers config requests with `403` until a token is set.
Also complete the models that get the warning.

## Candle checkpoint filenames: ZIP 9 migration

The Rust/Candle worker's maintained Candle 0.10.2 backport replaces yanked ZIP 7
with ZIP 9. This adoption is a **breaking minor change**, because ZIP 9 changes
how two classes of non-ASCII NPZ/PTH archive filenames are decoded:

| Filename bytes and ZIP flag | ZIP 7 name | ZIP 9 name |
| --- | --- | --- |
| Valid UTF-8 bytes `C3 A9`, UTF-8 flag (bit 11) clear | `├⌐` (CP437) | `é` (UTF-8) |
| Invalid UTF-8 byte `82`, UTF-8 flag set | `�` (replacement character) | `é` (CP437 fallback) |

ZIP 9 tries UTF-8 first regardless of the flag, then falls back to CP437.
Ordinary ASCII, correctly flagged UTF-8, and CP437 filenames whose bytes are
not valid UTF-8 retain their names. Checkpoint loading does not extract archive
entries to filesystem paths.

To retain a previous tensor/member name in an affected archive, regenerate it
with that intended name encoded as valid UTF-8 and the ZIP UTF-8 flag set. For
example, encode `├⌐` itself as UTF-8 to retain that ZIP 7 name, rather than
reusing unflagged `C3 A9` bytes. Regenerate invalid flagged filenames using the
intended Unicode name. This migration applies to ZIP-backed NPZ/PTH checkpoints;
the Safetensors format is unaffected.

## Chat function tools: `strict`

`/v1/chat/completions` now enforces `tools[].function.strict: true`: every call
to a strict tool that the response returns has arguments that match its
`parameters` schema. Earlier releases accepted the flag and ignored it, so a
strict tool could receive arguments of the wrong type, missing required keys,
or undeclared keys.

- **Validation is the guarantee.** When the turn ends, every strict call's
  arguments are validated against the tool's full JSON Schema (Draft 2020-12,
  the same verifier as a strict `response_format`). This runs for every model
  the worker serves, whatever its tool-call format or grammar backend. A call
  that breaks its schema ends the turn with a `MODEL_OUTPUT_PARSE_ERROR` error
  instead of reaching the client. When streaming, a strict call's deltas, and
  anything generated after them, are sent once the turn has been validated, so
  a client never receives arguments that are then declared invalid.
- **A grammar makes violations unlikely.** With the `xgrammar` backend and the
  Qwen XML (`qwen3_coder`) or Hermes JSON (`qwen25`) tool-call format, the
  worker also compiles each strict tool's schema into an XGrammar structural
  tag. The tag applies with every `tool_choice`: with `auto` the model may
  answer in text or call a tool, and any call it makes is constrained.
  Required keys must be present and undeclared keys cannot appear. Optional
  keys may be omitted, and nullable values (`anyOf: [T, {type: "null"}]`) may
  be `null`. Values follow their own schema: types, `enum`, `const`,
  `$ref`/`$defs`, object and array structure, and numeric bounds. A non-strict
  tool in the same request keeps free arguments.

  What the grammar cannot express is constrained less and left to validation.
  It is never a reason to refuse the request:
  - XGrammar 0.1.32 compiles some keywords without enforcing them, for example
    `multipleOf`, `uniqueItems`, `not`, `if`/`then`, `oneOf` (compiled as
    `anyOf`), `pattern` beside `format` or a length bound, assertions beside
    `$ref`, and string assertions on Qwen XML parameters.
  - A Qwen XML parameter whose value the layout cannot constrain is free text,
    and the other parameters stay constrained. Examples: a union of a scalar
    with another non-null type (`anyOf: [integer, string]`), an `enum` of mixed
    types, a nullable string whose `enum` lists the string `"null"`.
  - A tool the grammar would constrain to something else keeps a free argument
    body, and the other tools stay constrained. Examples: a `$ref` outside
    `#/$defs/...` or `#/definitions/...` (such as `"$ref": "#"`), a listed
    value that does not match its `type`, and with Qwen XML a parameters
    object that is not a plain object of named properties (a top-level `anyOf`,
    `allOf`, `$ref`, `patternProperties`, more than 256 properties).
  - A request without a structural tag runs with the grammar a non-strict
    request gets: none for `auto`, the forcing grammar for `required` and a
    named choice, and the `response_format` grammar when the request sets
    one. This covers the other grammar backends, the Gemma 4, GLM and Muse
    tool-call formats, a request that also sets `response_format`, and schemas
    XGrammar's schema cache would conflate (two subschemas that differ only
    under a property named `description`, `title`, `default` or a similar
    annotation keyword).
- **Routing.** A request with a strict tool, `tool_choice: "required"`, or a
  named `tool_choice` now runs on the model's `grammar_profile` (for example
  `:no-spec`), like a `response_format` grammar, because speculative decoding
  bypasses the grammar backend. Before this change a forced `tool_choice` ran
  on the requested speculative profile, where the forcing grammar did not
  apply. With `tool_choice: "none"` no tool is called, so strict tools alone
  do not change the profile. Roll out the gateway before the workers: a newer
  worker behind an older gateway receives these requests on the base model and
  resolves them to the grammar profile, which it may not have loaded.
- **Rejection.** A strict tool fails the request with `400 unsupported_field`
  before generation only when its arguments could not be validated:
  - two function tools share a name;
  - its `parameters` do not describe an object;
  - the schema uses `unevaluatedProperties`, which the verifier cannot
    evaluate within its pattern budget;
  - the backend cannot compile the structural tag.

  Strict tools are also refused on the direct SGLang and MLX
  `/v1/chat/completions` routes of a standalone server, because those routes
  return the engine's own tool calls without validating them. Remote-backed
  models pass `strict` to their upstream unchanged.
- **Responses.** `/v1/responses` now accepts `strict: true` on a function tool
  and translates it to the chat tool's `function.strict`, so the rules above
  apply to it. Earlier releases refused it with `400 unsupported_field`. A
  refusal names the Responses field, `tools[i].strict` or `tools[i].parameters`.
  An omitted `strict` is not strict on either route, while OpenAI's Responses
  API tries strict mode whenever the schema allows it.

## SDK connector jobs and connections: removed

The Python and TypeScript SDKs no longer submit jobs that read from or write to
a connector URI (`postgres://`, `s3://`, `upload://`), and no longer manage
connections. This is a **breaking minor change**. It skips the deprecation
window below: no server in this repository implements these requests, so the
methods had nothing to call here.

- `client.connections` is removed, with the client options that only it used:
  `control_plane_url` and `org` (Python), `controlPlaneUrl` and `org`
  (TypeScript). Python raises `TypeError` for them; untyped TypeScript code can
  still pass them, and they are ignored.
- `client.jobs.execute` and `client.jobs.repair` are removed.
- `client.jobs.submit` takes inline items only. A URI `source`, or any `sink`
  other than `"return"` or its alias `"default"`, fails in the client before a
  request is sent. The connection, field-map, output-field, execution and
  idempotency-key arguments are removed, and passing one is an error. In
  TypeScript, a removed option set to `null` or `undefined` is ignored.
- `client.jobs.wait` no longer returns early for a job that was planned and
  never executed. It polls until its timeout and then raises
  `job_wait_timeout`.

`client.jobs.results` decodes dense vectors only, so the steps below replace a
connector job that stored dense embeddings. For any other output, call the
matching client method, such as `client.score` or `client.extract`, and write
what it returns to your store.

To migrate a dense `encode` job:

1. Read the rows in your own code and pass them to `client.jobs.submit` as
   inline items: `source=[...]` (Python) or `{ source: [...] }` (TypeScript).
2. Wait for the job to finish with `client.jobs.wait`.
3. Read the results with `client.jobs.results`.
4. Before you write them to your store, check that the job's `state` is
   `succeeded`, that `retrieved` equals `total_items`, and that every item has
   `success` set to true and a `dense` vector. `client.jobs.wait` also returns
   for a job that failed, was suspended or was cancelled.
5. Match results to rows by position: a complete result set is in the order in
   which you submitted the items. Do not match on a result's `id`, which can be
   one the server generated.

Inline jobs send the same request as before.

## Model configs with a `license` field: 0.14.0 or later

0.14.0 adds an optional `license` field to model configs. Every config in
`packages/sie_server/models` has it. 0.13.0 and earlier reject a config with the
field:

- **Mounted model configs.** The server stops at start. Use the model configs of
  the same release as the image.
- **During an upgrade.** A 0.13.0 worker does not accept a model that you add or
  change if its config has the field. Requests for that model get `503` with the
  code `PROVISIONING` until every worker of its pool runs 0.14.0. If you changed
  only a field such as `max_sequence_length`, the worker serves the model with
  its old config instead. Other models keep serving.
- **After a rollback to 0.13.0.** 0.13.0 workers do not accept a config that you
  stored in `sie-config` with the field. Repair these configs before the
  rollback. Send the requests to `sie-config`, not to the gateway, which returns
  only a short summary on the same path:
  - A model that you added: read its config with
    `GET /v1/configs/models/<model id>`, remove the field, and send the rest with
    `PUT` to the same path.
  - A built-in model that you changed or gave a new profile: remove the change
    with `DELETE` on the same path. If an alias points at the model, move the
    alias first. To send the change again without the field is not enough: 0.13.0
    does not restore it correctly when `sie-config` starts, and then other models
    of the bundle can get `503` too.

  The same steps also work after the rollback.

The field does not change how a model is served. Leave it out of the configs you
send while you may still go back to 0.13.0.

## Built-in models replaced with `PUT` before 0.14.0

0.13.0 and earlier do not record that a model config in the `sie-config` store
came from `PUT /v1/configs/models/<model id>`. So after an upgrade from one of
these versions, a field or profile that such a `PUT` removed from a built-in
model comes back. The values that a complete config changed stay. If it named
only other weights, such as another `hf_id`, nothing comes back.

To remove it for good, send the same complete config with `PUT` again after the
upgrade. From 0.14.0, `sie-config` marks a complete config stored by `PUT` with a
first comment line and restores it exactly. Older versions ignore this line, and
drop it when they store the model again.

## Image vectors of SigLIP models

Since 0.14.0, the SIE images use Pillow 13, which resizes tall pictures slightly
differently. In our test with 1,408 portrait photos, vectors of three SigLIP
models changed by less than 0.004 (cosine distance), and 99% of the changed ones
by less than 0.0008. Searches found the right photo as often as before. From
0.16.0, SIE resizes pictures as before 0.14.0 again, so you do not need to encode
them again.

This document defines SIE's compatibility commitments: what constitutes a breaking change, how deprecations are communicated, and what must be true before declaring 1.0.

---

## Current Status

All SIE packages are at **0.x pre-release** (currently 0.1.x). Per [SemVer 2.0.0](https://semver.org/), the public API is not considered stable during 0.x. However, as packages are published to PyPI, npm, and OCI registries, we make the commitments described below to provide predictability for early adopters.

---

## Versioning Scheme

### SIE Release Version

Artifacts produced by this repository share a **single version number**,
managed by [release-please](https://github.com/googleapis/release-please). An
SIE release bumps these artifacts together:

| Artifact | Registry | Example |
|----------|----------|---------|
| `sie-sdk` | PyPI | 0.1.6 |
| `sie-langchain`, `sie-llamaindex`, `sie-haystack`, `sie-dspy`, `sie-crewai`, `sie-chroma` | PyPI | 0.1.6 |
| `@superlinked/sie-sdk`, `@superlinked/sie-langchain`, `@superlinked/sie-llamaindex`, `@superlinked/sie-chroma` | npm | 0.1.6 |
| `sie-cluster` Helm chart | OCI (`ghcr.io/superlinked/charts`) | 0.1.6 |
| `sie-server`, `sie-gateway` Docker images | ghcr.io | 0.1.6 |

`sie-server` and `sie-gateway` are distributed as Docker images rather than PyPI packages.

The Alibaba Cloud, AWS, Azure, and Google Cloud Terraform modules are
independently versioned libraries. Their public repositories own their source,
compatibility policy, tags, releases, and Terraform Registry versions. A
Terraform module version does not identify an SIE, image, or Helm chart
version; consumers pin a tested combination deliberately.

**Why one SIE release version:** It simplifies compatibility reasoning for the
SDK, server, gateway, images, and Helm chart. The version skew detection (see
below) depends on this guarantee.

### SemVer Interpretation

During **0.x** (current):

- **Patch** (0.1.x → 0.1.y): Bug fixes, documentation, internal refactoring. No breaking changes.
- **Minor** (0.x.0 → 0.y.0): New features, may include breaking changes. Breaking changes are documented in the CHANGELOG with a `BREAKING CHANGES` section and accompanied by a migration guide.

After **1.0**:

- **Patch** (1.0.x → 1.0.y): Bug fixes only.
- **Minor** (1.x.0 → 1.y.0): New features, backward-compatible. Deprecated features may be removed only after the deprecation window.
- **Major** (x.0.0 → y.0.0): Breaking changes permitted.

---

## Breaking Change Definition

A **breaking change** is any modification that can cause existing working code, deployments, or integrations to fail without user action. Specifically:

### Server API (breaking)

- Removing or renaming an endpoint (e.g., removing `/v1/encode`)
- Changing the HTTP method of an endpoint
- Removing or renaming a required or optional request field
- Changing the type or semantics of an existing request or response field
- Changing the structure of a successful response body (e.g., renaming `items[].dense.values` to `items[].dense.data`)
- Removing or renaming a response header that clients depend on (e.g., `X-SIE-Server-Version`)
- Changing an error code string (e.g., renaming `MODEL_LOADING` to `MODEL_NOT_READY`)
- Changing the default wire format (currently msgpack)

### Server API (not breaking)

- Adding a new endpoint
- Adding a new optional request field with a backward-compatible default
- Adding a new field to a response body
- Adding a new response header
- Adding a new error code
- Performance improvements that do not change observable behavior
- Adding a new model to the catalog

### Python SDK (breaking)

- Removing or renaming a public method on `SIEClient` or `SIEAsyncClient` (e.g., `encode`, `score`, `extract`, `list_models`, `watch`, `create_pool`, `get_pool`, `delete_pool`, `get_capacity`, `wait_for_capacity`)
- Changing the signature of a public method in a non-backward-compatible way (removing a parameter, changing a parameter from optional to required)
- Removing or renaming a public type (`Item`, `EncodeResult`, `SparseResult`, `ScoreResult`, `ExtractResult`, `ScoreEntry`)
- Removing or renaming a public exception class (`SIEError`, `SIEConnectionError`, `RequestError`, `ServerError`, `ProvisioningError`, `PoolError`, `ModelLoadingError`, `LoraLoadingError`)
- Changing the type of a return value

### Python SDK (not breaking)

- Adding a new method to `SIEClient` / `SIEAsyncClient`
- Adding a new optional parameter to an existing method
- Adding a new type or exception class
- Adding a new field to a result type

### TypeScript SDK (breaking)

Same criteria as the Python SDK, applied to `SIEClient` and its types in `@superlinked/sie-sdk`.

### Helm Chart (breaking)

- Removing or renaming a values.yaml key (e.g., renaming `gateway.replicas` to `gateway.replicaCount`)
- Changing the default value of an existing key in a way that alters behavior
- Removing a template
- Changing label selectors on StatefulSets or Deployments (causes rolling update failures)

### Helm Chart (not breaking)

- Adding a new values.yaml key with a backward-compatible default
- Adding a new template
- Updating default image tags

### Framework Integrations (breaking)

- Removing or renaming a public class (e.g., `SIEEmbeddings` in `sie-langchain`)
- Changing constructor parameters in a non-backward-compatible way

### Environment Variables (breaking)

- Removing or renaming a documented environment variable (e.g., renaming `SIE_DEVICE` to `SIE_COMPUTE_DEVICE`)
- Changing the semantics of an existing environment variable value

### Environment Variables (not breaking)

- Adding a new environment variable with a default that preserves existing behavior
- Test-harness variables (`SIE_FAKE_MEMORY_BUDGET`, `SIE_FAKE_FAULTS`) are development tooling, not part of the compatibility surface; they may change without deprecation

### CLI (breaking)

- Removing or renaming a CLI command or flag (e.g., `sie-server serve` or the `sie-gateway` binary)

### Gateway Rust crate

For a binary that embeds the `sie-gateway` crate, the `sie_gateway::composition` module is the supported surface: it may change between minor releases with a changelog entry. The crate's other modules are private.

### Terraform Modules (breaking)

- Removing or renaming a variable (e.g., renaming `cluster_name` to `name`)
- Removing or renaming an output
- Changing the type of an existing variable or output
- Removing a resource that users depend on

### Terraform Modules (not breaking)

- Adding a new variable with a default value
- Adding a new output
- Updating provider version constraints

### Model Configuration (not breaking)

- Adding, removing, or modifying model configuration files (`packages/sie_server/models/*.yaml`). Model configs are operational, not part of the public API. Users may add their own model configs.

---

## Deprecation Policy

### During 0.x (current)

Deprecated features are kept for at least **2 minor versions** before removal.

**Example:** If a feature is deprecated in 0.2.0, the earliest it can be removed is 0.4.0.

### After 1.0

Deprecated features are kept for at least **2 minor versions** before removal, and removal requires a new major version.

### How Deprecations Are Communicated

1. **CHANGELOG.md** — Every deprecation is listed under a `Deprecations` section in the release notes.
2. **Runtime warnings** — Deprecated SDK methods and server parameters emit `FutureWarning` (Python) or `console.warn` (TypeScript) on use, including the version in which the feature will be removed and what to use instead. `FutureWarning` is used instead of `DeprecationWarning` so that notices are visible to application users by default (see [PEP 565](https://peps.python.org/pep-0565/)).
3. **Documentation** — Deprecated features are marked in docs with a deprecation notice, the replacement, and the planned removal version.
4. **Code comments** — Deprecated code is annotated with `# Deprecated in 0.x.0, remove in 0.y.0` (or equivalent).

---

## Changed defaults

### Secure defaults in 0.14.0

Release 0.14.0 changes eleven defaults, as breaking changes. An earlier version
of this page, and the log messages of 0.11.0 to 0.13.0, announced them for
0.13.0. **0.13.0 shipped with the old defaults.** The options that restore or
adopt each behaviour have existed since 0.11.0, except `SIE_ALLOWED_HOSTS`,
which is new in 0.14.0.

| Surface | Up to 0.13.0 | From 0.14.0 | To keep the old behaviour |
| --- | --- | --- | --- |
| `sie-server serve` bind | `0.0.0.0` | `127.0.0.1`. The images still listen on every interface | `--host 0.0.0.0` or `SIE_SERVER_HOST=0.0.0.0` |
| `sie-server` beyond loopback, the images included | No authentication | A token is required. Without `SIE_AUTH_TOKEN`, the server generates one | `SIE_AUTH_MODE=none` |
| `sie-server` on loopback without authentication | A request whose `Host` does not name this machine is answered, with a warning. `Origin` is not checked | A request whose `Host` or `Origin` does not name this machine gets `400` | `SIE_ALLOWED_HOSTS=<name>`, or token authentication, which replaces the check |
| Rust/Candle worker bind | `0.0.0.0` | `127.0.0.1` | `SIE_SERVER_HOST=0.0.0.0` (the image sets it) |
| Gateway in token mode, a repeated `Authorization` header whose values carry different tokens, include one it cannot read, or carry a token only after the first value | The later values are ignored, with a warning | `401` | Send one `Authorization` header |
| Gateway binary beyond loopback with `SIE_AUTH_MODE` unset | Starts without authentication | Refuses to start | `SIE_AUTH_MODE=none`, or `token` with `SIE_AUTH_TOKENS` |
| Telemetry | On unless disabled | Off unless `SIE_TELEMETRY_ENABLED=1` | `SIE_TELEMETRY_ENABLED=1` |
| Helm `gateway.auth.mode` | `none` | `token`, with a generated Secret (`gateway.auth.generateToken=true`) | `gateway.auth.mode=none` |
| Helm `workers.auth.enabled` | `false` | `true` | `workers.auth.enabled=false` |
| Helm `workers.networkPolicy.enabled` | `false` | `true` | `workers.networkPolicy.enabled=false` |
| Helm `telemetry.enabled` | `true` | `false` | `telemetry.enabled=true` |

`ServerInfo.user`, `working_dir` and `pid` are deprecated and always `""`, `""`
and `0`. They are removed no earlier than 0.15.0.

**Why.** A server that anyone on the network can call runs inference and loads
models at its owner's cost. Telemetry should be a choice, not a default.

**How to migrate.**

A plain `sie-server serve` that only this machine calls needs no change.

Docker, before:

```bash
docker run -p 8080:8080 ghcr.io/superlinked/sie-server:latest-cpu-default
curl http://localhost:8080/v1/models
```

Docker, after: the same command starts the server, and clients send its token.
Set your own token, publish on loopback, and keep the data directory:

```bash
export SIE_BASE_URL=http://localhost:8080 SIE_API_KEY=$(openssl rand -hex 24)
SIE_AUTH_TOKEN=$SIE_API_KEY docker run -p 127.0.0.1:8080:8080 -e SIE_AUTH_TOKEN \
  -v sie-data:/app/.cache/sie ghcr.io/superlinked/sie-server:latest-cpu-default
curl -H "Authorization: Bearer $SIE_API_KEY" $SIE_BASE_URL/v1/models
```

Without `-e SIE_AUTH_TOKEN`, read the generated token with
`docker exec <container> cat /app/.cache/sie/auth-token`. The SDKs read
`SIE_API_KEY` when their base URL comes from `SIE_BASE_URL`; otherwise pass the
token as `api_key` or `apiKey`.

Without `SIE_AUTH_TOKEN`, a container that ran on 0.13.0 can stop at start: the
server keeps a generated token only in a directory that belongs to the user it
runs as and that its group and others cannot write to. Set `SIE_AUTH_TOKEN` for
a container that runs as another user (`docker run --user`), and for one whose
volume on `/app/.cache/sie` does not meet this.

A server reached from another machine, before:

```bash
sie-server serve
```

After:

```bash
SIE_AUTH_TOKEN=<token> sie-server serve --host 0.0.0.0
```

Helm: upgrade in two steps, so that clients have the token before the gateway
requires it.

```bash
helm upgrade sie-cluster oci://ghcr.io/superlinked/charts/sie-cluster \
  --namespace sie -f values.yaml \
  --set gateway.auth.mode=none \
  --set workers.auth.allowUnauthenticated=true
# after the gateway and worker rollouts finish and your clients have the token:
helm upgrade sie-cluster oci://ghcr.io/superlinked/charts/sie-cluster \
  --namespace sie -f values.yaml
```

Follow the [chart README](deploy/helm/sie-cluster/README.md#upgrading-from-0130-or-earlier)
before you run them. It says what to put in `values.yaml` first, which of the two
settings to leave out if your gateway already requires tokens or you keep worker
auth off, and how to check that the gateway requires the token afterwards. With
`gateway.healthMode=ws`, always use the two steps: in one step, some requests get
`503` until the gateway rollout ends.

`--reuse-values` keeps the old defaults. The render fails when `mcpEdge` or
`placementApplier` is enabled without a gateway token, when `extraEnv` sets an
auth variable that the chart now owns, and when the oauth2-proxy edge is
combined with gateway token auth. The
[chart README](deploy/helm/sie-cluster/README.md#upgrading-from-0130-or-earlier)
has the setting for each, and shows how to read the generated token.

To go back to 0.13.0, give `helm rollback` the revision number. Without one, Helm
returns to the previous revision, which after the two steps is the first one:
0.14.0 with a gateway and workers that require no token. If you added or changed
models on 0.14.0, first check their configs for a
[`license` field](#model-configs-with-a-license-field-0140-or-later).

A 0.13.0 worker can hang when a request makes it load a model, and holding
traffic until the worker is ready does not prevent that. 0.14.0 fixes it.
Loading the models at start avoids it: if you may go back to 0.13.0, first set
`preloadModels` for each worker lane, with `helm upgrade --version 0.13.0`;
`helm rollback` then restores that setting too. List only models that ship in
the image for the lane's bundle, because the worker stops at start when the list
names another one, such as a model added through `sie-config`. The
[0.13.0 chart README](https://github.com/superlinked/sie/blob/v0.13.0/deploy/helm/sie-cluster/README.md#warm-workers-for-latency-bound-lanes)
says how to check that every model was loaded, and which pools cannot use the
setting. A model that a request still has to load can hang the worker. If a
worker hangs, upgrade again.

## Migration Guides

For every breaking change, we provide a migration guide. Migration guides are included in the CHANGELOG entry for the release and, for significant changes, as a standalone section in the release notes.

A migration guide includes:

1. **What changed** — Exact description of the breaking change.
2. **Why** — Rationale for the change.
3. **How to migrate** — Step-by-step instructions with before/after code examples.
4. **Automated migration** (when feasible) — Scripts or codemods that automate the migration.

---

## Version Skew Policy

SIE uses version negotiation headers (`X-SIE-SDK-Version`, `X-SIE-Server-Version`) to detect version mismatches between SDK clients and servers/gateways.

**Supported skew:** SDK and server/gateway must share the same **major** version and be within **1 minor version** of each other.

| SDK Version | Server Version | Status |
|-------------|----------------|--------|
| 0.1.6 | 0.1.6 | Supported (exact match) |
| 0.1.6 | 0.2.0 | Supported (1 minor version apart) |
| 0.1.6 | 0.3.0 | Warning (2+ minor versions apart) |
| 0.1.6 | 1.0.0 | Warning (different major version) |

When a skew is detected — including major-version mismatches — the SDK logs a warning. It does not block requests, but users should upgrade to avoid encountering incompatibilities.

---

## 1.0 Criteria

SIE will declare 1.0 when all of the following are true:

### API Stability

- [ ] Server API (`/v1/encode`, `/v1/score`, `/v1/extract`, `/v1/models`) has been unchanged for at least 3 minor releases
- [ ] Python SDK public interface (`SIEClient`, `SIEAsyncClient`, types, exceptions) has been unchanged for at least 3 minor releases
- [ ] TypeScript SDK public interface has been unchanged for at least 3 minor releases
- [ ] Helm chart values.yaml structure has been unchanged for at least 2 minor releases

### Quality and Correctness

- [ ] Full matrix evaluation (full model catalog) passes with >95% pass rate on GKE
- [ ] Quality targets exist and are met for all supported models
- [ ] Performance baselines documented for representative hardware (L4, A100-40GB, A100-80GB)

### Production Readiness

- [ ] At least 2 external design partners running SIE in production
- [ ] Load testing validates autoscaling behavior under stress
- [ ] Observability stack (Prometheus, Grafana, alerting) validated end-to-end
- [ ] Documentation complete: quickstart, configuration reference, deployment guides, cloud deployment guide

### Publishing

- [ ] All SIE release artifacts published to public registries (PyPI, npm, ghcr.io, OCI Helm)
- [ ] CI/CD pipeline runs tests, linting, and type checking on every PR
- [ ] Release automation produces changelogs and publishes artifacts on tag

### Multi-Cloud

- [ ] Terraform modules available for GCP (GKE), AWS (EKS), and Azure (AKS)
- [ ] Deployment validated on at least 2 cloud providers

---

## References

- [SemVer 2.0.0](https://semver.org/)
- [Conventional Commits](https://www.conventionalcommits.org/)
- [CHANGELOG.md](CHANGELOG.md) — Release history
