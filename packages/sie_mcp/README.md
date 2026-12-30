# sie-mcp: the SIE MCP edge

<!-- mcp-name: io.github.superlinked/sie-mcp -->

Run SIE's document jobs as an MCP server **in your own cloud**. Any Claude surface
(Claude Code, the desktop app, claude.ai, Cowork) connects to it and offloads heavy,
private document work to open models on your GPUs, then works from the small artifact it
gets back. The raw bytes and any PII reach your edge, never the model API.

`sie-mcp` is a lightweight `sie_sdk` client: no GPU and no model weights. It holds one
cluster credential, exposes the document tools below over streamable-HTTP MCP, and
authenticates clients with a connector secret.

The offload is context management as much as it is privacy and cost. A parsed artifact
is roughly 85% fewer tokens than native document ingestion (the text plus a rendered
image per page), which does three things at once: it cuts the token bill, it keeps raw
bytes and PII on the cluster, and it keeps the agent's context window small. The last
one matters because models measurably degrade as context fills (context rot, the
lost-in-the-middle effect), so an agent that works from artifacts instead of raw
documents stays accurate deeper into a session and hits context compaction later. The
effect is strongest for `docs_to_markdown` (near-lossless density win); the summarize
and extract tools trade some information for even smaller context.

![SIE MCP edge architecture: Claude connects over MCP to the sie-mcp edge in your VPC, which holds the cluster credential and calls the SIE gateway and GPU workers](https://raw.githubusercontent.com/superlinked/sie/main/packages/sie_mcp/docs/architecture.png)

> Editable source: [`docs/architecture.excalidraw`](https://github.com/superlinked/sie/blob/main/packages/sie_mcp/docs/architecture.excalidraw), open at [excalidraw.com](https://excalidraw.com) or the VS Code / Obsidian Excalidraw plugin.

The package is two things:

- **The server** you deploy: `sie-mcp serve`. For one coding agent on your own machine,
  `sie-mcp stdio` [runs the same tools as a child process](#use-it-from-a-coding-agent-on-your-machine).
- **The install-pack generator** users run to connect: `sie-mcp plugin-pack`. It packages the
  document skills (parse, summarize, entity extraction, PII redaction) as MCP-backed Claude
  Code and claude.ai install assets, so users process large documents without reading the
  source files into agent context.

New here? Jump to [Try it in two minutes](#quick-install-for-an-existing-hosted-edge).

## What It Exposes

The MCP server exposes these tools:

- `docs_to_markdown`: convert PDF, scans, images of pages, Office files, or HTML
  to markdown.
- `summarize_document`: summarize a document or text input through the cluster.
- `extract_entities`: extract zero-shot entity labels such as person,
  organization, date, or amount. An entity of a document has a `page`: the page, slide
  or sheet it starts on. It is left out when it is not known. DOCX, HTML and CSV files
  have no pages.
- `redact_pii`: return redacted text and redaction counts.
- `answer_questions`: answer questions grounded in supplied document text.
- `describe_image`: caption and classify an image.
- `extract_structured`: extract schema-valid JSON from document text.
- `generate_structured`: generate constrained JSON, regex, or grammar output.

The generated Claude Code skill pack includes:

- `superlinked-docs`: general document offload skill.
- `parse-document`: calls `docs_to_markdown`.
- `summarize-document`: calls `summarize_document`.
- `extract-entities`: calls `extract_entities`.
- `redact-pii`: calls `redact_pii`.

The redaction MCP tool intentionally does not return a placeholder-to-original
map. That keeps original PII from being handed back to the calling model. Do not
use this flow when de-redaction is required.

## Credentials Model

There are two different credentials:

- Server operator credential: `SIE_API_KEY`, used by the MCP edge to call the SIE
  cluster gateway. Only the edge process should have this.
- Server connector-credential map: `SIE_MCP_CONNECTOR_SECRETS`, read by the MCP
  edge to validate clients. Give users their connector secret, not the cluster
  API key. Client-side shell examples use the singular
  `SIE_MCP_CONNECTOR_SECRET` only to construct an authorization header.

The edge also needs `SIE_BASE_URL`, the gateway URL for the SIE cluster. For an
in-cluster Helm deployment this can be left unset and the chart points at the
gateway service. Outside the chart, an absent `SIE_BASE_URL` means SIE Serverless
when `SIE_API_KEY` is set, as in the SDK. With neither set, `sie-mcp serve` uses
`http://localhost:8080` and `sie-mcp stdio` ends with an error. A blank
`SIE_BASE_URL` with `SIE_API_KEY` set is a startup error.

## Use It From A Coding Agent On Your Machine

A coding agent can start `sie-mcp` itself and speak MCP over stdin and stdout. This
needs [uv](https://docs.astral.sh/uv/), an SIE API key and a `sie-mcp` release after
0.15.0, and no port, connector secret or host list. In Claude Code:

```bash
claude mcp add --scope user superlinked-docs -e SIE_API_KEY="$SIE_API_KEY" -- uvx --python 3.12 sie-mcp@latest stdio
```

In an agent that reads a JSON file with `mcpServers`, such as Cursor:

```json
{
  "mcpServers": {
    "superlinked-docs": {
      "command": "uvx",
      "args": ["--python", "3.12", "sie-mcp@latest", "stdio"],
      "env": { "SIE_API_KEY": "replace-with-api-key" }
    }
  }
}
```

The agent keeps the key in its own configuration file. To use your own cluster, set
`SIE_BASE_URL` to its gateway URL as well. The key is then optional.

The process opens no port and ends when the agent closes it, so the connector secret,
anonymous access, allowed hosts and OAuth settings below have no effect on it. The
model, GPU lane and size settings apply as usual. As over HTTP, a tool takes a
document's bytes in the call and never opens a file by its path. The agent writes those
bytes as base64 itself, so this suits small files. Logs go to stderr. The process works
from its own folder, so a path in a variable such as `SSL_CERT_DIR` must be absolute.

## Quick Install For An Existing Hosted Edge

Use this when an operator has already given you:

- An MCP URL such as `https://mcp.example.com/mcp`.
- A connector secret.

From the repo root:

```bash
export SIE_MCP_URL="https://mcp.example.com/mcp"

uv run --package sie-mcp sie-mcp plugin-pack \
  --cluster-label my-sie-cluster \
  --mcp-url "$SIE_MCP_URL"
```

The generated pack is written to
`packages/sie_mcp/dist/superlinked-docs-plugin/` and contains no connector
credential:

- `INSTALL.md`: endpoint-specific install commands.
- `superlinked-docs-skill.zip`: uploadable claude.ai skill ZIP.
- `claude-code/*/SKILL.md`: Claude Code skills in local skill layout.
- `cowork/superlinked.md`: Cowork install notes, when included.

Install it into Claude Code:

```bash
cd packages/sie_mcp/dist/superlinked-docs-plugin
export SIE_MCP_CONNECTOR_SECRET='replace-with-connector-secret'

claude mcp add --scope user --transport http superlinked-docs \
  "$SIE_MCP_URL" \
  --header "Authorization: Bearer $SIE_MCP_CONNECTOR_SECRET"

mkdir -p ~/.claude/skills
cp -R claude-code/* ~/.claude/skills/
unset SIE_MCP_CONNECTOR_SECRET
```

Restart Claude Code after adding the MCP server and skills.

## Generate Only The claude.ai Skill ZIP

Use the full plugin pack for normal installs. If you only need the uploadable
claude.ai skill ZIP:

```bash
uv run --package sie-mcp sie-mcp skill-zip
```

By default this writes
`packages/sie_mcp/dist/superlinked-docs-skill.zip`.

## Run A Local Edge Against A Cluster

Use this when you have a cluster gateway URL and, if required, a cluster API key.
This starts only the lightweight MCP edge locally; document processing still runs
on the configured SIE cluster. When `SIE_BASE_URL` is an https URL without
userinfo, the edge's calls to it carry `User-Agent: sie-mcp/<version>`, or
`User-Agent: sie-mcp` when the package version is unknown. Other URLs keep the
SDK's default user agent.

```bash
export SIE_BASE_URL="https://gateway.example.com"
export SIE_API_KEY='replace-with-cluster-api-key'       # omit if the gateway has no auth
export SIE_MCP_CONNECTOR_SECRETS="local-dev-secret:local-dev"

uv run --package sie-mcp sie-mcp serve --host 127.0.0.1 --port 8088
```

In another shell, verify the server:

```bash
curl -s http://127.0.0.1:8088/healthz
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8088/mcp
```

Expected result:

- `/healthz` returns `{"status":"ok"}`.
- `/mcp` returns `401` without a connector secret.

## Model And GPU Selection

The skills and the calling agent are model-agnostic. Each tool picks its model
on the edge, in this order: the call's optional `model` argument (the skills do
not pass one), then the env var below, then a built-in default.

| Tool(s) | Model env var | Default |
| --- | --- | --- |
| `docs_to_markdown` | `SIE_MCP_DOCLING_MODEL`, `SIE_MCP_VLOCR_MODEL` | `docling`, `zai-org/GLM-OCR` |
| `extract_entities` | `SIE_MCP_EXTRACT_MODEL` | `urchade/gliner_multi-v2.1` |
| `redact_pii` | `SIE_MCP_PII_MODEL` | `urchade/gliner_multi_pii-v1` |
| `describe_image` | `SIE_MCP_CAPTION_MODEL`, `SIE_MCP_EMBED_MODEL` | Florence-2, CLIP |
| `summarize_document`, `extract_structured`, `generate_structured` | `SIE_MCP_GENERATE_MODEL` | `Qwen/Qwen3.5-4B` |
| `answer_questions` | `SIE_MCP_ENCODE_MODEL`, `SIE_MCP_RERANK_MODEL`, `SIE_MCP_GENERATE_MODEL` | bge-m3, `Qwen/Qwen3-Reranker-0.6B`, the generate model |

**GPU lanes.** `SIE_MCP_GPU` sets the default lane for every tool. Each tool also
has a per-tool override that falls back to `SIE_MCP_GPU` when unset, so a
multi-lane cluster can route each tool to its own hardware (e.g. embeddings on
`l4`, generation on `rtx6000`):

| Tool(s) | GPU env var |
| --- | --- |
| `docs_to_markdown` | `SIE_MCP_DOCS_GPU` |
| `extract_entities`, `redact_pii` | `SIE_MCP_EXTRACT_GPU` |
| `summarize_document`, `extract_structured`, `generate_structured` | `SIE_MCP_GENERATE_GPU` |
| `describe_image` | `SIE_MCP_IMAGE_GPU` |
| `answer_questions` | `SIE_MCP_QA_GPU` |

Example for a cluster whose 4B generation model is pinned on `rtx6000`:

```bash
export SIE_MCP_GENERATE_MODEL="Qwen/Qwen3.5-4B"   # already the default
export SIE_MCP_GENERATE_GPU="rtx6000"             # route generation to its lane
export SIE_MCP_GPU="l4"                            # everything else on l4
```

## Running Against SIE Serverless

Set `SIE_API_KEY` and leave `SIE_BASE_URL` unset to run the edge against SIE
Serverless at `https://api.superlinked.com`. A `SIE_BASE_URL` that is set but
blank, as `docker run -e SIE_BASE_URL="$SIE_BASE_URL"` passes when the shell
variable is empty, stops the edge at startup instead. SIE Serverless serves every default above except
the two `describe_image` models. The VL-OCR model, the three `answer_questions`
models and the generation model are models that SIE Serverless keeps loaded,
so their first call does not wait for a model to start.

| Tool | Default not served | What to set |
| --- | --- | --- |
| `describe_image` | `microsoft/Florence-2-base-ft` (caption) and `openai/clip-vit-base-patch32` (tags) | No replacement: SIE Serverless serves no captioning model on the `extract` path. Run `describe_image` against a cluster that serves Florence-2. |

A self-hosted cluster serves `zai-org/GLM-OCR` from the `transformers5` or
`sglang-vision-extract` bundle. A cluster without either sets
`SIE_MCP_VLOCR_MODEL` to a VL-OCR model it serves, for example
`opendatalab/MinerU2.5-Pro-2604-1.2B` from the `default` bundle. Without it,
documents where Docling extracts text convert as before, and a PDF or image
that Docling returns little or no text for fails with an error that names
`SIE_MCP_VLOCR_MODEL`.

## Smoke Test The MCP Tool Path

The repository includes a small MCP client at
`packages/sie_mcp/docs/examples/mcp_smoke.py`. It connects exactly like a
connector client: remote streamable HTTP plus an Authorization bearer secret.

List the tools:

```bash
uv run --package sie-mcp python packages/sie_mcp/docs/examples/mcp_smoke.py \
  --url http://127.0.0.1:8088/mcp \
  --secret local-dev-secret \
  --list
```

Convert a sample HTML document to markdown:

```bash
uv run --package sie-mcp python packages/sie_mcp/docs/examples/mcp_smoke.py \
  --url http://127.0.0.1:8088/mcp \
  --secret local-dev-secret \
  --file packages/sie_mcp/docs/examples/sample.html \
  --filename sample.html \
  --engine docling
```

For a quick custom document:

```bash
printf '<h1>Hello</h1><p>local smoke test</p>' > /tmp/sie-mcp-smoke.html

uv run --package sie-mcp python packages/sie_mcp/docs/examples/mcp_smoke.py \
  --url http://127.0.0.1:8088/mcp \
  --secret local-dev-secret \
  --file /tmp/sie-mcp-smoke.html \
  --filename smoke.html \
  --engine docling
```

The first model-backed request can be slow while the cluster loads models.

## Run The Tests

Run the package tests from the repo root:

```bash
uv run --package sie-mcp python -m pytest packages/sie_mcp/tests
```

For a focused check of the plugin-pack and document-offload path:

```bash
uv run --package sie-mcp python -m pytest \
  packages/sie_mcp/tests/test_offload.py \
  packages/sie_mcp/tests/test_plugin_pack.py \
  packages/sie_mcp/tests/test_skill_zip.py
```

Useful lightweight checks:

```bash
git diff --check
```

## Generate A Plugin Pack For The Local Edge

Once the local edge is running, generate an install pack that points at it:

```bash
uv run --package sie-mcp sie-mcp plugin-pack \
  --cluster-label local-dev \
  --mcp-url http://127.0.0.1:8088/mcp \
  --out-dir /tmp/sie-mcp-plugin-pack

export SIE_MCP_CONNECTOR_SECRET='local-dev-secret'
```

Then follow `/tmp/sie-mcp-plugin-pack/INSTALL.md`.
The guide contains a placeholder; retrieve the local-only connector secret from
your environment or local secret store when running its install command.

## Build And Run The Docker Server

Build from the repo root:

```bash
docker build -t sie-mcp:local -f packages/sie_mcp/Dockerfile .
```

Run the container with `SIE_BASE_URL`, `SIE_API_KEY` and `SIE_MCP_CONNECTOR_SECRETS`
exported as above. Without a value, `-e` passes each one from your environment, so the
secrets do not appear on the command line:

```bash
docker run --rm -p 8088:8088 \
  -e SIE_BASE_URL \
  -e SIE_API_KEY \
  -e SIE_MCP_CONNECTOR_SECRETS \
  sie-mcp:local
```

Then reuse the smoke-test commands above with
`http://127.0.0.1:8088/mcp`.

## Deploy With Helm

The Helm chart has an optional `mcpEdge` section. A typical hosted deployment has
one public HTTPS host for the MCP edge and a connector secret for users.

The commands below use `local-dev-secret` as a local-only demo connector secret.
Replace it before any shared or production deployment.

Create the connector secret:

```bash
kubectl -n sie create secret generic sie-mcp-connector-secrets \
  --from-literal=connector-secrets="local-dev-secret:local-dev"
```

The edge also needs a token for the gateway it calls. From 0.14.0 the in-cluster
gateway requires one by default, and the chart does not render an edge without
it. Copy the token that the chart generated in the Secret
`<release fullname>-gateway-token`. For the release `sie` used here, the fullname is
`sie-sie-cluster`, or `sie` when you installed with a bundled cloud overlay
(`values-aws.yaml`, `values-gke.yaml`, `values-aks.yaml` or `values-ack.yaml`), which
sets `fullnameOverride`. `helm get notes sie -n sie` prints the command with the
rendered name:

```bash
FULLNAME=sie-sie-cluster   # sie with a bundled cloud overlay
TOKEN=$(kubectl -n sie get secret "${FULLNAME}-gateway-token" \
  -o jsonpath='{.data.SIE_AUTH_TOKEN}' | base64 -d)
[ -n "$TOKEN" ] && kubectl -n sie create secret generic sie-mcp-cluster-api-key \
  --from-literal=api-key="$TOKEN"
```

A release installed with chart 0.13.0 or earlier has no such Secret, so these commands
create nothing. Upgrade it first, as the chart README describes under
[Upgrading from 0.13.0 or earlier](https://github.com/superlinked/sie/blob/main/deploy/helm/sie-cluster/README.md#upgrading-from-0130-or-earlier).

If you set `gateway.auth.tokenSecretName`, use one token from that Secret instead.
The edge sends the whole value, so it must be a single token.

This Secret is a copy. When you replace the gateway token, delete
`sie-mcp-cluster-api-key`, create it again with the new token and restart the edge,
which reads it only at start.

Enable the edge:

Replace the example `v0.7.1` image tag below with the SIE release you want
to deploy.

The edge Ingress carries connector secrets and OAuth tokens, so the chart
requires TLS for it. This example issues the certificate with cert-manager
(installed in the cluster) and Let's Encrypt:

```bash
helm upgrade sie deploy/helm/sie-cluster -n sie --reuse-values \
  --set mcpEdge.enabled=true \
  --set mcpEdge.image.repository=ghcr.io/superlinked/sie-mcp \
  --set mcpEdge.image.tag=v0.7.1 \
  --set mcpEdge.existingSecretName=sie-mcp-connector-secrets \
  --set mcpEdge.clusterApiKey.existingSecretName=sie-mcp-cluster-api-key \
  --set mcpEdge.publicUrl=https://mcp.example.com \
  --set mcpEdge.ingress.enabled=true \
  --set mcpEdge.ingress.host=mcp.example.com \
  --set ingress.tlsConfig.enabled=true \
  --set ingress.tlsConfig.mode=cert-manager \
  --set ingress.tlsConfig.certManager.email=ops@example.com
```

To use a certificate you manage instead, create a `kubernetes.io/tls` Secret
named `<release fullname>-mcp-tls` (here `sie-sie-cluster-mcp-tls`, or `sie-mcp-tls` with
a bundled cloud overlay) and set only `ingress.tlsConfig.enabled=true`. When TLS terminates in front of the Ingress,
set `ingress.tlsConfig.mode=disabled`. `mcpEdge.ingress.allowPlaintext=true`
serves the edge over plain HTTP, which exposes connector secrets and OAuth
tokens on the network; use it only on a private network.

For an external gateway instead of the in-cluster gateway, put that gateway's API
key in `sie-mcp-cluster-api-key` and add:

```bash
--set mcpEdge.clusterBaseUrl=https://gateway.example.com
```

Verify:

```bash
kubectl -n sie rollout status deploy/sie-mcp --timeout=180s
curl -s https://mcp.example.com/healthz
```

Then generate a user install pack:

```bash
uv run --package sie-mcp sie-mcp plugin-pack \
  --cluster-label my-sie-cluster \
  --mcp-url https://mcp.example.com/mcp
```

Keep the real connector secret in connector configuration or a local secret
store. The generated pack contains only placeholder-based instructions.

## How Users Use It In Claude Code

After installing the generated pack, users can ask Claude Code to process files
without reading the source file into context directly. Examples:

```text
Parse ./contracts/vendor-agreement.pdf.
Summarize ./reports/quarterly-board-pack.pdf.
Extract person, organization, date, and amount entities from ./invoices/batch.pdf.
Redact PII from ./support/customer-ticket.pdf.
```

The skill instructions tell Claude Code to:

1. Read source bytes only.
2. Base64-encode the bytes.
3. Call the connected Superlinked MCP tool.
4. Write returned artifacts under `processed/`.
5. Answer from the processed artifact instead of the original file.

## Troubleshooting

`401` from `/mcp` means the connector secret is missing or wrong. Retrieve the
secret into `SIE_MCP_CONNECTOR_SECRET`, then re-run the placeholder-based
`claude mcp add ...` command from `INSTALL.md`.

With `SIE_MCP_ALLOW_ANONYMOUS=true` and no `SIE_MCP_ALLOWED_HOSTS`, the edge
serves anonymous requests only from this machine. The client address must be
loopback, and the `Host`, and the `Origin` when sent, must be `127.0.0.1`,
`localhost` or `[::1]` at the port the edge listens on. Anything else gets `403`
or `421`, so neither another machine nor a web page can use the edge to spend
`SIE_API_KEY`. A request with a valid connector secret is not limited. Setting
`SIE_MCP_ALLOWED_HOSTS` lifts this limit and opens the anonymous edge to whoever
reaches those hosts, such as clients of a published container port or a proxy.

An anonymous edge refuses with `403` any request that carries `Forwarded`,
`X-Forwarded-For`, `X-Forwarded-Host` or `X-Real-IP`. A proxy on the same machine
connects from loopback, so its clients would otherwise count as local, and a proxy
that sends none of these headers cannot be told apart. An edge behind a proxy
needs `SIE_MCP_ALLOWED_HOSTS`, and a connector secret if it is reachable beyond
this machine.

The OAuth and metadata routes (`/.well-known/...`, `/register`, `/authorize`,
`/token`) and `/healthz` are exempt from these checks. On an anonymous edge they
grant nothing beyond anonymous access.

`/healthz` works but tools fail usually means the edge cannot call the SIE
cluster. Check `SIE_BASE_URL`, `SIE_API_KEY`, and cluster worker availability.

The first document request can take longer than later requests because model
workers may need to start or load weights.

claude.ai custom connectors require a public HTTPS MCP URL and the OAuth bridge.
For hosted deployments, export the public origin before starting the MCP edge:

```bash
export SIE_MCP_PUBLIC_URL='https://mcp.example.com'
```

The OAuth metadata advertises this origin as the authorization server, so pin it
on every exposed deployment. Unpinned, the edge serves OAuth metadata only when the
request `Host` is loopback or listed in `SIE_MCP_ALLOWED_HOSTS`, and ignores
`X-Forwarded-Host`.
