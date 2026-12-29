# Publish a model version and roll it back

This guide publishes a new version of a model, for example a fine-tuned
checkpoint, on a cluster with `sie-config` and the gateway (the
`sie-cluster` Helm chart), and rolls it back, without failing a request and
without restarting a gateway or worker.

Clients keep calling one public name. Each version is its own model id, and
the public name is a model alias that `sie-config` distributes to every
gateway. Publishing moves the alias to the new version; rolling back moves it
to the old one. When the versions are LoRA adapters of one base model, the
alias moves between adapters of one loaded model instead: see
[Versions that are LoRA adapters of one model](#versions-that-are-lora-adapters-of-one-model).

## How it works

- **One id per version.** A model id always maps to the same weights. A new
  version, for example `acme/classifier-v2`, is a new model id with its weights
  at a new path. The old version, `acme/classifier-v1`, stays in the catalog.
- **The public name is an alias.** `PUT /v1/configs/aliases/{alias}` on
  `sie-config` points an alias such as `acme/classifier` at a version. Clients
  send `model="acme/classifier"`, as they would send a model id.
- **Gateways apply an alias change without a restart.** `sie-config` serves the
  aliases in `GET /v1/configs/export` and a fingerprint of them,
  `model_aliases_hash`, on `GET /v1/configs/epoch`. Each gateway polls the epoch
  every 30 seconds and fetches the export again when the fingerprint differs
  from the aliases it holds, so an alias change takes effect on every gateway
  within one poll interval. Aliases do not travel over NATS.
- **In-flight requests finish on the version they started on.** A gateway
  resolves the alias when it admits a request and queues the work for that
  version's model id. Work already queued for `v1` runs on `v1` after the alias
  moves.
- **Both versions serve during the switch.** Until every gateway has polled,
  some gateways route the alias to `v1` and others to `v2`. Both are loaded, so
  either answers.
- **The switch can move traffic between workers.** Each version is routed to
  the pool its config names. When `v2` is assigned a pool of its own, it loads
  only on that pool's workers, and the switch moves the traffic from `v1`'s
  workers to `v2`'s.
- **The old version stays loaded for rollback.** A worker unloads a model only
  to make room for another (least recently used first) or, when
  `SIE_IDLE_EVICT_S` is set, after it has been idle that long. While `v1` stays
  loaded, a rollback is an alias move with no load time.
- **The alias belongs to one cluster.** Each cluster has its own `sie-config`,
  so an alias write switches the gateways of that cluster only. See
  [Rolling out across clusters and regions](#rolling-out-across-clusters-and-regions).

An alias written through `sie-config` replaces an alias of the same name from
`SIE_GATEWAY_MODEL_ALIASES` or the gateway's built-in aliases. A model id always
resolves before an alias, so `sie-config` refuses an alias named like an
existing model.

## Before you start

- `sie-config` must be reachable with its admin token (`SIE_ADMIN_TOKEN`); every
  write below needs it as a bearer token. Read tokens cannot write.
- Gateways must read their configuration from `sie-config`
  (`SIE_CONFIG_SERVICE_URL`, the Helm default).
- Decide where `v2` loads ([Choose where the new version loads](#choose-where-the-new-version-loads)).
- Enable the config store (`config.configStore.enabled=true` in Helm) so the
  model configs and aliases written below survive a `sie-config` restart.
  Helm then also sets `SIE_CONFIG_RESTORE=true`; outside Helm, set both
  `SIE_CONFIG_STORE_DIR` and `SIE_CONFIG_RESTORE=true`, since `sie-config`
  reloads stored models and aliases only with the restore flag.
  The chart makes the volume writable for `sie-config` through `fsGroup: 1000`;
  set `config.podSecurityContext.fsGroup` if your cluster needs another group.
  Without a store they live only in `sie-config`'s memory: a restart forgets
  them, and gateways then drop the aliases too, so the public name stops
  resolving until you write it again.
- Leave `SIE_IDLE_EVICT_S` unset on `v1`'s workers, or longer than the window
  in which you may roll back, so an idle `v1` stays loaded.

From 0.14.0 the gateway and the workers require a token by default. The chart README
shows how to read the [gateway token](../deploy/helm/sie-cluster/README.md#gateway-token)
and the [worker token](../deploy/helm/sie-cluster/README.md#worker-token). Export them
first, as `SIE_API_KEY` and `WORKER_TOKEN`; the Python examples read them too. Then set
the variables that the examples use:

```bash
CONFIG_URL=http://sie-config:8080   # sie-config, for example through kubectl port-forward
GATEWAY_URL=http://sie-gateway:8080
ADMIN="Authorization: Bearer $SIE_ADMIN_TOKEN"
CLIENT="Authorization: Bearer $SIE_API_KEY"      # a gateway client token
WORKER_URL=http://localhost:8081    # one worker: kubectl port-forward pod/<worker pod> 8081:8080
WORKER="Authorization: Bearer $WORKER_TOKEN"     # the worker token
```

Some steps ask one worker directly. Forward a port to each worker's pod in turn.
These requests need the worker token, not the gateway token.

A pod with several worker containers (`worker-0`, `worker-1` and so on) is
different: its sidecar chooses the container that gets a model, and a direct request
can load the model on another one. [Pin](#3-warm-up-the-new-version) the model there
instead of warming it directly. Once it is loaded, ask the container that holds it:
each has its own port, `workers.common.port` (8080 by default) plus the container's
number, and `GET /v1/models/<model id>` returns `"loaded": true` on the right one.

## Choose where the new version loads

**Load `v2` on the same workers as `v1` only when both versions fit in a
worker's memory at the concurrency you serve**, counting what the engine
reserves per request (for example a KV cache) as well as the weights. A worker
that runs out of memory makes room by evicting the least recently used model,
which can be `v1` while it still serves the alias. Measure both versions on
one worker at your target concurrency before you choose this. While `v2` loads
on a worker that serves `v1`, the load competes with `v1`'s requests on that
worker, so expect `v1`'s tail latency to rise during the warm-up.

Otherwise give `v2` capacity of its own and let the switch move traffic across
workers:

- Run a worker group in a separate queue pool, for example `surge`: set
  `workers.pools.<name>.queuePool: surge` in Helm and declare `surge` under
  `queueRouting.staticQueuePools`. This can be extra GPUs added for the
  rollout, or the pool the previous release used.
- Put `pool: surge` in `v2`'s model config. Workers apply only the model
  configs of their own pool, so `v2` loads on the `surge` workers and never on
  `v1`'s, and requests for `v2` are queued for the `surge` workers.

`v1` keeps its workers until you retire it, so a rollback moves traffic back to
workers that still hold `v1`. Alternating two pools release after release (the
next version goes to the pool `v1` used) keeps one pool for the serving version
and one for the next.

## 1. Store the new weights under a new path

Write the new version's weights next to the old ones, never over them. With
the cluster cache (`workers.common.clusterCache.url`), give each version its
own repository directory in the Hugging Face cache layout:

```text
s3://<bucket>/models/models--acme--classifier-v1/snapshots/<revision>/...
s3://<bucket>/models/models--acme--classifier-v2/snapshots/<revision>/...
```

Workers read the local cache, then the cluster cache, then the Hugging Face
Hub. For weights mounted into the worker instead, use a new directory and set
`weights_path` to it.

## 2. Add the new version beside the old one

Write the new version's model config to `sie-config`. Copy the old version's
config and change the id, the weights location and, when `v2` gets its own
workers, the `pool`:

```bash
curl -fsS -X PUT "$CONFIG_URL/v1/configs/models/acme/classifier-v2" -H "$ADMIN" \
  --data-binary @- <<'YAML'
sie_id: acme/classifier-v2
hf_id: acme/classifier-v2
hf_revision: <revision>
pool: surge            # omit to load v2 on v1's workers
tasks:
  encode:
    dense:
      dim: 768
profiles:
  default:
    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter
    max_batch_tokens: 16384
YAML
```

`sie-config` distributes the config to gateways and workers. The weights load
on the first request for `acme/classifier-v2`, so adding the version does not
move traffic or memory yet.

If the public name is not an alias yet, point it at the current version once
before the rollout, and move clients to the public name:

```bash
curl -fsS -X PUT "$CONFIG_URL/v1/configs/aliases/acme/classifier" -H "$ADMIN" \
  -d '{"target": "acme/classifier-v1"}'
```

## 3. Warm up the new version

Send requests to the new version by its id. The first one loads the weights;
the SDK waits while the model loads:

```python
import os

from sie_sdk import SIEClient

GATEWAY_URL = "http://sie-gateway:8080"
NEW_VERSION = "acme/classifier-v2"

with SIEClient(GATEWAY_URL, api_key=os.environ["SIE_API_KEY"]) as client:
    client.encode(NEW_VERSION, {"text": "warm-up"}, provision_timeout_s=900)
    assert client.get_model(NEW_VERSION)["loaded"]
```

Each worker loads a version the first time it takes work for it, and that work
waits for the load. Continue until every worker of `v2`'s pool has loaded the new
version. The gateway's `GET /health` lists each worker's `loaded_models`. It lists
the workers of all pools, and `name` is the name of the worker's pod, so when `v2`
has a pool of its own, look only at the pods of that pool:

```bash
curl -fsS "$GATEWAY_URL/health" -H "$CLIENT" | jq '[.workers[] | {name, loaded: (.loaded_models | index("acme/classifier-v2") != null)}]'
```

Warm a worker that is still missing directly, with
`SIEClient(WORKER_URL, api_key=os.environ["WORKER_TOKEN"])` and the same request,
or pin the model as below. More requests through the gateway may never reach it: the
gateway sends text generation to workers that already have the model loaded.

Compare the new version's outputs with what you expect before you move any
traffic. Clients of `acme/classifier` still reach `v1` throughout.

**A worker that restarts starts empty.** It loads a version again on the first
request for it, and that request waits or is refused until the load ends. To
have a worker load its versions by itself, pin them in their queue pool:

```yaml
queueRouting:
  staticQueuePools:
    surge:
      gpus:
        l4: 0              # the workers' machine profile
      pinnedModels:
        - acme/classifier-v2
```

List every machine profile of the pool under `gpus`; `0` requires no minimum
number of workers. Workers whose profile is not listed get no pins. Workers of
the pool load a pinned model as soon as they have its config, also
when you added it through `sie-config`, and never evict it. The `default` entry
of `staticQueuePools` takes no pins, so give pinned versions a queue pool of their
own there. Pinning does not
keep a worker out of service while it loads, so run more than one worker if a
restart must not interrupt the version. A pinned load that fails is not retried
until a request asks for the model, so after a restart check that the version is
in `loaded_models`, and send a warm-up request if it is not.

If a warm-up request fails with `MODEL_LOAD_FAILED`, ask the worker itself for the
reason. The gateway reports every load failure as permanent:

```bash
curl -fsS "$WORKER_URL/v1/models/acme/classifier-v2" -H "$WORKER" | jq '{state, last_error}'
```

- `state` is `failed` and `last_error.permanent` is `false`: the worker refuses the
  model during a cooldown, whose length is in its log. Wait until `state` is
  `available`, then repeat the warm-up request to this worker.
- `state` is `available`: the cooldown is over, and `last_error` describes the last
  attempt. Repeat the warm-up request to this worker now.
- `last_error.permanent` is `true`, for example for a missing repository or no
  access to it: fix the cause and restart the worker.

Then check `loaded_models` again.

## 4. Switch the public name

```bash
curl -fsS -X PUT "$CONFIG_URL/v1/configs/aliases/acme/classifier" -H "$ADMIN" \
  -d '{"target": "acme/classifier-v2"}'
```

The response names the previous target, so record it for the rollback:

```json
{"alias": "acme/classifier", "target": "acme/classifier-v2", "previous_target": "acme/classifier-v1",
 "changed": true, "epoch": 12, "model_aliases_hash": "…", "distribution": "epoch_export"}
```

A gateway has applied the switch when it lists the alias on the new version:

```python
with SIEClient(GATEWAY_URL, api_key=os.environ["SIE_API_KEY"]) as client:
    assert "acme/classifier" in client.get_model("acme/classifier-v2")["aliases"]
```

`GATEWAY_URL` reaches one gateway replica per request, so wait one poll
interval (30 seconds) after the first replica reports the alias before you
treat the switch as complete everywhere.

## 5. Roll back

Move the alias back. Nothing loads, because `v1` is still in memory on its
workers:

```bash
curl -fsS -X PUT "$CONFIG_URL/v1/configs/aliases/acme/classifier" -H "$ADMIN" \
  -d '{"target": "acme/classifier-v1"}'
```

If `v1` was evicted in the meantime, warm it up by its id first (step 3), then
move the alias.

## 6. Retire the old version

Once you no longer need a rollback, delete the old version's config. Its
workers are then free for the next version, or can be removed if they were
added for the rollout:

```bash
curl -fsS -X DELETE "$CONFIG_URL/v1/configs/models/acme/classifier-v1" -H "$ADMIN"
```

`sie-config` refuses to delete a model an alias points at, or to replace it
with a config that drops a profile or an adapter an alias targets
(`409 model_aliased`), so neither can take the public name down. Delete its
weights from the cache after the delete has reached the workers.

## Versions that are LoRA adapters of one model

A version can be a LoRA adapter of a base model that several versions share.
The model's config declares the adapters, one worker holds them in slots beside
one copy of the base, and an alias target names the adapter after the model:

```text
acme/policy?lora=policy-v8
```

A request through the alias runs on `acme/policy` with `policy-v8` selected, as
if the caller had named the adapter. Moving the alias to
`acme/policy?lora=policy-v7` moves the next requests to the other adapter, with
no restart, no load and no second copy of the base.

**Declare the adapters before the model loads.** Adding an adapter to
`lora_paths` changes the model's config. Each worker then drains the model,
unloads it and loads it again on its next request, so the model refuses requests
while it loads. Two ways to publish a version that the loaded config does not
declare:

- declare names for coming versions in advance, with the ids or paths their
  weights will have. The in-process label-token adapter fetches an adapter when a
  request first selects it, so the weights need not exist before that. Check
  that the serving adapter you use loads LoRAs on demand too;
- or publish the changed config as a new model id on workers of its own, and
  move the alias there as in the steps above.

**Leave spare slots.** A worker keeps at most `SIE_MAX_LORAS_PER_MODEL` adapters
of a model resident (default 10), and loading one more evicts the least recently
used. Set it to at least the serving version, the version you would roll back
to, the next version and any other adapters in use, or the warm-up can evict an
adapter that serves traffic.

**Upgrade every gateway and worker first.** A gateway that reads aliases from
`sie-config` but predates this form treats such an alias as an unknown model. It
does not serve the base model in its place. A gateway so old that it reads no
aliases from `sie-config` (0.11.6 and earlier) knows only its own
`SIE_GATEWAY_MODEL_ALIASES`: if that has the same alias, it keeps serving the
target it finds there.

1. Declare the adapters, pin their revisions and point the public name at the
   serving one:

   ```yaml
   profiles:
     default:
       adapter_options:
         loadtime:
           lora_paths:
             policy-v7: {id: acme/policy-v7, revision: <commit>}
             policy-v8: {id: acme/policy-v8, revision: <commit>}
   ```

   ```bash
   curl -fsS -X PUT "$CONFIG_URL/v1/configs/aliases/acme/classifier" -H "$ADMIN" \
     -d '{"target": "acme/policy?lora=policy-v7"}'
   ```

2. Warm the new adapter on **every** worker that serves the model. Each worker
   loads an adapter the first time it takes a request for it and answers
   `LORA_LOADING` until it is resident, so an adapter that is warm on one worker
   is still cold on the next:

   ```python
   import os

   from sie_sdk import SIEClient

   MODEL = "acme/policy"
   WORKER_URL = "http://localhost:8081"

   with SIEClient(WORKER_URL, api_key=os.environ["WORKER_TOKEN"]) as client:
       client.extract(
           MODEL,
           {"text": "warm-up"},
           output_schema={"spam": {"type": "noul"}},
           options={"lora": "policy-v8"},
       )
   ```

   `spam` stands for one of the model's own labels. Warm a model that generates
   text with a generation instead:
   `client.generate(MODEL, "warm-up", max_new_tokens=1, lora_adapter="policy-v8")`.
   `extract` waits while the adapter loads, usually for up to a minute, and then
   raises a `LoraLoadingError`, or a `ProvisioningError` when its provision timeout
   ends first. `generate` does not wait: it raises a `ServerError` with the code
   `LORA_LOADING`. Repeat the request after a few seconds. A 400 that says the LoRA
   failed to load is final until you fix the adapter, and names the reason. If a
   503 keeps coming back, look for the load failure in the worker's log.

   Send the request to each worker itself, as above. The gateway does not know
   which adapters a worker holds, so repeated requests through it can keep reaching
   a worker that is already warm. Then check the worker's own `GET /v1/models`,
   which returns the resident names in `lora_adapters`:

   ```bash
   curl -fsS "$WORKER_URL/v1/models/acme/policy" -H "$WORKER" | jq '.lora_adapters'
   ```

   Repeat this step on a worker that restarted, also for the version you would roll
   back to. A pinned model loads again by itself. Adapters that the model config lists
   in `preload_loras` load with the model and need no request of their own. When the
   option is not set, SGLang preloads all of `lora_paths`, and the in-process label-token
   adapter preloads none.

   On the label-token adapter, list the serving version and the one you would roll
   back to. List only adapters whose weights exist: the model does not load if one
   of them cannot be loaded. Upgrade every worker before you set the option on this
   adapter, because older workers refuse a model config that has it. Changing the
   option reloads the model.

   The in-process label-token and SGLang adapters fill that list. For the
   embedding adapters that load LoRAs through PEFT it stays empty: they load
   the declared adapters with the model, so warming the model is enough.

3. Switch, and check the answers. A label-token model whose adapters carry a
   scoring config returns the adapter's `version` with every decision:

   ```bash
   curl -fsS -X PUT "$CONFIG_URL/v1/configs/aliases/acme/classifier" -H "$ADMIN" \
     -d '{"target": "acme/policy?lora=policy-v8"}'
   ```

   Both versions are the same model id, so `aliases` alone does not show the
   switch. A gateway lists the served name of the adapter each alias selects in
   `alias_loras`:

   ```python
   with SIEClient("http://sie-gateway:8080", api_key=os.environ["SIE_API_KEY"]) as client:
       assert client.get_model(MODEL)["alias_loras"]["acme/classifier"] == "policy-v8"
   ```

4. Roll back by moving the alias to `acme/policy?lora=policy-v7`. Nothing loads
   while `policy-v7` is still resident. An adapter without traffic is the first
   to be evicted when a worker needs a slot.

Work admitted before a switch finishes on the adapter it was admitted for. The
rest of the steps above apply unchanged, including the order across clusters and
regions: declare and warm the adapter in every region, then switch one region at
a time.

What a caller of such an alias sees:

- A request that also names an adapter (`lora_adapter`, `lora` or `lora_id`) is
  accepted only if it names the one the alias selects. Another adapter is
  refused with `400` (`422` on `/v1/systemone`), and so is an explicit `null`
  where that selects the base model. The alias pins the version; a caller who
  wants to choose names the model itself.
- `acme/policy?lora=policy-v8` is an alias target, not a model id a request can
  send.
- The alias's adapter takes precedence over the `runtime.lora` of the profile,
  which is a default that any request can override.
- `acme/classifier:fast` answers `404`: another profile is another loaded model,
  and the alias names an adapter of one.
- On an SGLang generation profile with any adapter that is not preloaded, a
  request with `n` or `best_of` above 1 is refused, because every request through
  the alias selects an adapter. The base model serves such requests, and warming
  the adapter does not change the refusal. Check for them before you move a public
  name from a plain model to an adapter.
- `system_fingerprint` is derived from the model id and the gateway version, so
  it does not change when the alias moves to another adapter of the same model.
- A model with a remote fallback profile serves requests through the alias from
  its own workers only, because the remote profile does not serve the adapter.

## Rolling out across clusters and regions

An alias lives in one cluster's `sie-config`, and each cluster's gateways read
only their own. A deployment with a cluster per region therefore switches one
region at a time, which is also the safest order:

1. Give the new version the same model id and the same weights (same
   revision) in every cluster, so one alias target means the same model
   everywhere.
2. Add and warm up `v2` in every cluster (steps 1 to 3). This moves no traffic.
3. Switch the alias in one cluster (step 4) and watch it.
4. Switch the remaining clusters one by one.

A rollback is per cluster too: move the alias back in each cluster that was
switched. Until every cluster is switched, regions serve different versions
under the same public name.

## Alias API reference

All routes are on `sie-config`. Writes need `SIE_ADMIN_TOKEN`; reads accept
`SIE_CONFIG_READ_TOKEN`, `SIE_AUTH_TOKEN` or `SIE_ADMIN_TOKEN`.

| Route | Effect |
|---|---|
| `GET /v1/configs/aliases` | `{"aliases": {alias: target}}` |
| `PUT /v1/configs/aliases/{alias}` | Body `{"target": "<spec>"}`. Creates or moves the alias |
| `DELETE /v1/configs/aliases/{alias}` | Removes the alias; removing an absent alias is a no-op |

- An alias is stored lower-cased. It starts with a letter or digit and may
  contain letters, digits, `.`, `_`, `/` and `-`, but not `..` or `__`.
- A target is a model id, a profile variant (`acme/classifier-v2:fast`) or a
  bundle-qualified spec (`default:/acme/classifier-v2`) that resolves in the
  catalog. Otherwise the write is refused with `422`.
- Any of them may end in `?lora=<name>`, an adapter that the target's profile
  declares, named as a request would name it: a served name in `lora_paths` or,
  for a model that does not generate text, also the adapter's id. For such a
  model, the id must not be the served name of another adapter. A name that is
  the served name of one adapter and the id of another cannot be selected. The
  name may contain letters, digits, `.`, `_`, `/` and `-`. Otherwise the write
  is refused with `422 alias_lora_not_declared`. A model write that would give
  an aliased name a second meaning is refused with `409 model_aliased`. If the
  model sends constrained generation to another profile (`grammar_profile`),
  that profile must have the same adapter under the same name, or those
  requests are refused with `400`. `sie-config` checks the declaration, not the
  model's code: a worker whose serving adapter has no LoRA support refuses the
  requests.
- Writing the current target again changes nothing and keeps the epoch.
- A bundle-qualified target pins the bundle. `sie-config` does not stop a
  later config change from moving the model out of that bundle; requests
  through the alias then fail with a bundle error until you move the alias,
  so re-point such an alias before you change the model's adapter.
- For encoding, scoring and extraction the gateway names the adapter to workers
  by its id or path in `lora_paths`. Workers must therefore run with the same
  `lora_paths` that `sie-config` holds. A deployment that rewrites those ids
  before its workers read the config, for example to local directories, cannot
  serve such an alias: the workers refuse the requests.
- `sie-config` stores at most 1024 aliases.
- A request for `acme/classifier:fast` reaches the `fast` profile of the
  alias's target unless the target names a profile itself. If the target
  names an adapter, the request answers `404`.

## Single server without a gateway

A single `sie-server` has no aliases. With hot reload enabled, editing a
model's config file in place makes the server drain that model's in-flight
requests, unload it and load it again, so the model refuses requests while it
loads. For a release without downtime, serve both versions under their own
ids and move clients from one id to the other.

## Verification

The CPU stack check in CI (`mise run cpu-stack`) runs three rollouts of a
weightless model through `sie-config`: one with both versions on the same
worker, one with the new version in a second pool on another worker, and one
between two adapters of one loaded model. Each
switches the alias to the new version and back while four clients send
requests through the gateway. It fails on any failed request, on a response
from neither version, when a switch has not reached every request a few
seconds before the next step, or when the p99 after the switch or after the
rollback exceeds `max(3 x baseline p99, baseline p99 + 250 ms)`. The warm-up
phase is reported but not bounded. `tools/ci/model_rollout.py` runs the same
sequence against any cluster.
