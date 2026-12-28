# Wire-contract golden fixtures

Language-neutral golden fixtures for the shapes that cross the SIE wire and are
otherwise hand-maintained in several codebases (gateway `rs`, server `py`, SDK
`py`, SDK `ts`). Each implementation round-trips these fixtures in its own CI so
**drift is caught in CI, not production** — the parity promise becomes
executable.

## Files

- `model_state.json` — the canonical `ModelState` values (`available`,
  `loading`, `loaded`, `unloading`, `failed`).
- `request_usage.json` — how the response `usage` block is partitioned. The
  gateway is the only writer of `settled_charge_fields`; everything a consumer
  meters lives in `terminal_unit_fields`. The two sets are disjoint and their
  union is the WHOLE block, which is what lets a consumer reject an undeclared
  key — a silently renamed meter — without also rejecting the settled charge
  that legitimately rides alongside it. See issue #3063 for the failure this
  exists to prevent.
  `optional_settled_charge_fields` lists the settled fields a settled response
  may omit; `credits_charged_decimal` is the charge with up to six decimals as
  a string such as `"0.140000"`, next to the integer `credits_charged`.
- `encode_request.json` — the encode request as the server accepts it at
  runtime: the body fields, the required ones, the `params` fields and the
  allowed values of `output_types` and `output_dtype`.
- `generate_request.json` — the top-level fields of a native generation
  request that the gateway and the server accept, the ones the server
  `openapi.json` leaves out, and fields both refuse with
  `400 unsupported_field`. The server test
  `packages/sie_server/tests/api/test_generate_field_contract.py`, the gateway
  test `generate_fields_match_the_shared_fixture` in `openapi.rs` and both SDK
  request tests read it.
- `score_request.json` and `extract_request.json` — the score and extract
  requests as the server accepts them at runtime: the body fields, the
  required ones and, for extract, the `params` fields.
  `packages/sie_server/tests/test_score_extract_request_contract.py` checks
  the runtime, both `openapi.json` documents and the matching cases of
  `sdk_requests.json` against them.
- `extract_response.json` — one extract result item as the server returns it
  on the HTTP and queue paths: its fields, the required ones, and for each kind
  of result row (entities, relations, classifications, objects) its fields,
  required keys and integer-array fields (`bbox`, pixel `[x, y, w, h]`), and
  `box`, the shape every integer-array field has in both documents (exactly
  four `int32` items).
  `packages/sie_server/tests/test_extract_response_contract.py` checks the
  runtime `ExtractResult` TypedDicts, both `openapi.json` documents and the
  Python SDK's required row keys against it.
- `model_info.json` — the field set of one `/v1/models` entry, split into
  `typed` (an SDK `ModelInfo` MUST declare it) and `excluded` (an SDK MUST NOT
  declare it, with the reason recorded per key).
- `oss_payload_store.json` — the cross-language Alibaba OSS payload contract.
  The gateway writes `prefix/plain_key`, the queue retains `plain_key`, and the
  sidecar accepts that key or the exact `full_reference`; Python and both Rust
  binaries load the same fixture to prevent prefix drift.
- `remote_routing.json` — remote routing of a model with a local and a remote
  profile, checked by the single server and the gateway: which abstract local
  states send a request for the bare model name to the remote profile, what
  `X-SIE-Remote` accepts and refuses, how a named profile is served, the
  `X-SIE-Fallback-Error` each failed attempt's status and error code yields,
  and the local refusal that answers a failed remote attempt.
- `cascade.json` — the second look of the two-stage decision helper, which both
  SDKs carry: how `fit_second_look` sets the limits of a question, which calls
  the second model gets, and what each input's result is when both models
  answer, when one cannot, and while the second is down. `second_failures` says
  which failures keep the first model's answer and which reach the caller.
- `retry_classification.json` — how the SDKs classify a non-2xx response to a
  buffered call: `retry` or `terminal` for the idempotent operations (encode,
  score, extract), for generation and for a job or batch submit, keyed by
  status, error code, whether a usable `Retry-After` is present, and whether
  the server says not to retry (`X-Should-Retry: false`). It also pins how a
  `Retry-After` value is parsed (delay seconds or an HTTP date; a past date
  means retry now).
- `sdk_requests.json` — the HTTP request each SDK sends for the same call to
  encode, score, extract, generate, the chat route and the Responses route:
  method, path, the headers that carry meaning, and the decoded body. Each
  case names one call;
  each SDK spells that call with its own options and must put the same request
  on the wire. The file states what counts as the same: paths are compared
  percent-decoded, a `null` member equals an absent one, and a case may list
  members an SDK is free to send at the server's default.
- `serving_disclosure.json` — remote serving: the `X-SIE-Remote: forbid`
  request header a caller sends to keep a request off remote upstreams, and the
  response headers that say which side served (`X-SIE-Served-By`,
  `X-SIE-Upstream`, `X-SIE-Fallback-Reason`, `X-SIE-Fallback-Error`), each with
  its allowed values or pattern. An SDK drops a value outside them.
- `upstream_failure_reasons.json` — the `reason` that names the class of a
  remote upstream's failure on a generation error, the fixed message an
  `inference_error` of each class carries in place of the worker's own text,
  and the terminal error object a worker publishes for one of them.
- `work_item.json` — the work item the gateway publishes on the work queue
  and a worker reads, as the JSON form of its named msgpack map: `full` with
  every field the gateway writes, in its order, and `minimal` with the fields
  it leaves out when unset absent.
- `work_result.json` — the result a worker publishes for one work item and
  the gateway reads, with its `units`, as the JSON form of its named msgpack
  map: `full` with every field the worker sidecar writes, in its order, and
  `minimal`, the error result the sidecar writes when an item fails before it
  runs. Every encoder of the result and of `UnitCounts` writes a named map, so
  a reader binds each value by its key and field order does not matter on the
  wire. That is why the gateway may declare the tail of `UnitCounts` in another
  order than the engine and the sidecar, and may read `gpu_second`, which
  neither writes: a field one side lacks is left out by the writer and read as
  absent. A positional array would bind values by index, so no encoder may
  write one.
- `worker_status.json` — the worker heartbeat the sidecar publishes on
  `sie.health.<worker_id>`: the exact `fields` it sends, the
  `omitted_when_empty` fields it leaves out when empty, and a fully populated
  `example`. A reader treats a missing field as its default, which is how an
  older worker's heartbeat without `unsupported_models` stays valid.

### Why `model_info.json` has two buckets

A "covered set" alone only catches fields an SDK forgot. It says nothing about
fields an SDK left out *on purpose*, so the next reader cannot tell an omission
from a decision — which is how `state`, `last_error`, `profiles` and
`pending_generation` sat undeclared in both SDKs for several releases. Listing
both buckets makes a new wire field fail the tests until someone consciously
puts it in one of them.

Today `excluded` holds only the OpenAI retrieve-model compat keys
(`id`/`object`/`created`/`owned_by`) that `GET /v1/models/{model}` merges in for
vanilla OpenAI clients.

## Adding a consumer

Point a test at the JSON and assert the implementation's enum/type matches the
fixture set. Current consumers:

- Python SDK — `packages/sie_sdk/tests/test_wire_contract.py` (asserts
  `typing.get_args(ModelState)` and `ModelInfo.__annotations__` match the
  fixtures, and that
  `RequestUsage`/`TERMINAL_UNIT_FIELDS`/`SETTLED_CHARGE_FIELDS` match
  `request_usage.json`), and
  `packages/sie_sdk/tests/client/test_retry_classification.py` (replays every
  `retry_classification.json` case through both clients against a local HTTP
  server). `test_wire_contract.py` also asserts the header names, values and
  patterns of `serving_disclosure.json` against the client constants and
  `RequestMetadata`.
  `packages/sie_sdk/tests/client/test_sdk_requests.py` issues every
  `sdk_requests.json` case through the sync and the async client against a
  local HTTP server and compares the request that arrived.
  `packages/sie_sdk/tests/test_cascade.py` runs every case of `cascade.json`
  through the sync and the async helper with a fake client.
  `packages/sie_sdk/tests/test_work_item_fixture.py` asserts that the keys of
  the `WorkItem` TypedDict are those of `full` in `work_item.json`, and that
  `minimal` carries every required key.
  `packages/sie_sdk/tests/test_work_result_fixture.py` asserts the same for
  the `WorkResult` TypedDict and `work_result.json`, less the keys it lists as
  not declared or not written.
- TypeScript SDK — `packages/sie_ts_sdk/tests/sdkRequests.test.ts` (issues every
  `sdk_requests.json` case through the client with a stubbed `fetch` and
  compares the request it sent; a case the SDK has no call for fails),
  `packages/sie_ts_sdk/tests/cascade.test.ts` (runs every case of
  `cascade.json` through the helper with a fake client),
  `packages/sie_ts_sdk/tests/wireContract.test.ts` (asserts the
  runtime `MODEL_STATES` and `MODEL_INFO_WIRE_FIELDS` arrays — the single
  sources the `ModelState` type and `WireModelInfo` interface are checked
  against — match the fixtures), and
  `packages/sie_ts_sdk/tests/retryClassification.test.ts` (replays every
  `retry_classification.json` case through the client with a stubbed `fetch`),
  and `packages/sie_ts_sdk/tests/remoteServing.test.ts` (checks the runtime
  `SERVED_BY_VALUES`, `FALLBACK_REASONS` and header patterns against
  `serving_disclosure.json`, then sends and parses the headers through the
  client).
- Gateway — `packages/sie_gateway/src/handlers/serving_disclosure.rs`
  (asserts that the `X-SIE-Served-By` and `X-SIE-Upstream` names and the
  served-by values it emits are the ones `serving_disclosure.json` declares,
  and checks every gateway vector of `remote_routing.json` through its
  handlers and its fallback refusal), and
  `packages/sie_gateway/src/queue/streaming.rs` (the reasons it admits and
  their messages are `upstream_failure_reasons.json`, and it reads the reason
  of its worker terminal error).
- Server — `packages/sie_server/tests/test_encode_request_contract.py` (checks
  `encode_request.json` against the server runtime, both `openapi.json`
  documents, the Python SDK `types.py`, the TypeScript SDK `types.ts` and the
  encode cases of `sdk_requests.json`. A surface that disagrees today is a
  strict expected failure that names the disagreement),
  `packages/sie_server/tests/adapters/test_remote_fallback.py` (each
  disclosure header the single server sends on a response served locally,
  remotely or through a bridge, and on the local refusal that answers a failed
  remote attempt, has a value or pattern `serving_disclosure.json` declares),
  `packages/sie_server/tests/api/test_remote_routing.py` (checks every
  single-server vector of `remote_routing.json` through the routing decision
  and the refusal that answers a failed remote attempt), and
  `packages/sie_server/tests/api/test_remote_chat.py` (the reasons and messages
  the server sends are `upstream_failure_reasons.json`), and
  `packages/sie_server/tests/processors/test_remote_chat.py` (a worker whose
  upstream answered 402 publishes its worker terminal error), and
  `packages/sie_server/tests/test_work_result_fixture.py` (the engine's
  `UnitCounts` has the fields of `units` in `work_result.json`, in order, and
  its IPC encoder writes them as a named map), and
  `packages/sie_server/tests/test_extract_response_contract.py` (checks
  `extract_response.json` against the runtime extract result TypedDicts, both
  `openapi.json` documents and the Python SDK's required row keys).
- Gateway — `packages/sie_gateway/src/queue/publisher/tests/work_item_fixture.rs`
  (the work item `WorkItemRef` encodes is `full` and `minimal` of
  `work_item.json`, key for key and in order), and
  `packages/sie_gateway/src/queue/publisher/tests/work_result_fixture.rs` (the
  inbox decodes both cases of `work_result.json`, reads every field of them,
  reads the fields its `NOT_WRITTEN` list names as absent, and binds `units`
  by key in any order).
- Gateway compositions — `packages/sie_gateway/tests/composition_contract/work_item.rs`
  (the encoder that `sie_gateway::composition` exports writes a batch of `full`
  and `minimal` of `work_item.json`, key for key and in order).
- Worker sidecar — `packages/sie_server_sidecar/src/publisher/tests/work_result_fixture.rs`
  (the work-queue encoder and the local-ingest answer encoder write `full` and
  `minimal` of `work_result.json` as named maps, key for key and in order, and
  the compact error that replaces an over-limit result keeps the fields of
  `full`).
- Worker sidecar — `packages/sie_server_sidecar/src/work_types/tests/work_item_fixture.rs`
  (`WorkItem` decodes both cases of `work_item.json` and reads every field of
  them but the ones its `NOT_READ` list names with a reason; a minimal item
  reads the missing fields as their defaults).
- Worker sidecar — `packages/sie_server_sidecar/src/health_publisher.rs`
  (the published key set equals `fields`, minus `omitted_when_empty` when those
  are empty) and gateway — `packages/sie_gateway/src/types/worker.rs` (the
  `example` and an older heartbeat without the omitted fields both parse) load
  `worker_status.json`.
- Downstream gateways assert that the members they inject are exactly
  `settled_charge_fields`, so a gateway that starts publishing a third field
  cannot reach production before every consumer has declared it.

The TS SDK carries extra tests the Python SDK does not need: its client re-maps
the `/v1/models` response (camelCasing three top-level keys), so a field can be
declared on the type and still never reach a caller. Those tests drive a fully
populated wire entry through `getModel`/`listModels`.

## Scope

This started as one slice (issue #1637): `ModelState` only. `request_usage.json`
(issue #3063) is the second, `model_info.json` (issue #3126) the third. Extend
the same directory with `ModelCapabilities` values, error codes, and status
messages as they are pinned. Codegen can come later if fixtures prove
insufficient.
