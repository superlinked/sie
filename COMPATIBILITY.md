# Compatibility Policy

> Last Updated: 2026-03-17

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
