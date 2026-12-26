# Security Policy

## Reporting a vulnerability

Report vulnerabilities privately. Do not open a public issue, pull request or
discussion for them.

- Use GitHub private vulnerability reporting:
  [report a vulnerability](https://github.com/superlinked/sie/security/advisories/new).
- If you cannot use it, email support@superlinked.com with "SIE security
  report" in the subject. Leave the details out of that first message: we reply
  with a private channel for them.

Include:

- the affected component: `sie-server`, the gateway, `sie-config`, `sie-mcp`, the
  Helm chart, an SDK or an integration;
- the version, image tag or commit;
- how to reproduce it, and the impact you observed.

We confirm receipt, keep you informed while we work on a fix, and credit you in
the advisory unless you ask us not to.

## Supported versions

| Version | Security fixes |
| --- | --- |
| The latest release | Yes |
| Older releases | No. Upgrade to the latest release. |

Fixes land on `main` and ship in the next release. There are no maintenance
branches. Advisories name the first fixed release.

## Deploying safely

What a default install exposes, and how to close it.

### Single server (`sie-server serve`, pip or Docker)

These defaults apply from 0.14.0. Up to 0.13.0 the server listened on every
interface and required no token.

- `sie-server serve` listens on `127.0.0.1`, so only this machine can reach it.
  The images listen on every interface inside the container. Publish the port
  on loopback, `-p 127.0.0.1:8080:8080`, unless other machines need it.
- A server that listens beyond loopback, as the images do, requires a token. Set
  it with `SIE_AUTH_TOKEN` (or comma-separated `SIE_AUTH_TOKENS`). Without one,
  the server generates a token and keeps it in `SIE_DATA_DIR`. Clients send it
  as `Authorization: Bearer <token>` or `x-api-key: <token>`; when both carry a
  token, `Authorization` is used. `/healthz`, `/livez` and `/readyz` stay open.
  Token authentication covers the HTTP port; the IPC socket and the engines'
  ports listen on this machine only.
- A loopback server without a token answers any program on this machine. It
  refuses a request whose `Host` or `Origin` does not name this machine, so a
  web page on another site cannot run inference on it or read its answers,
  directly or through DNS rebinding.
  `SIE_ALLOWED_HOSTS` adds names to that check. `SIE_AUTH_MODE=token` requires a
  token there too.
- `SIE_AUTH_MODE=none` turns authentication off. Anyone who can reach the port
  can then run inference, read `/ws/status`, and make the server load catalog
  models, which costs compute, disk and network. Do not use it on a network you
  do not control, unless an authenticating proxy is the only way in. In a
  container it also leaves out the `Host` and `Origin` check, so a web page open
  on the same machine can use a port published on `127.0.0.1`.

### Gateway

- The gateway authenticates requests with static tokens: set
  `SIE_AUTH_MODE=token` and `SIE_AUTH_TOKENS`. From 0.14.0 it refuses to start
  when `SIE_AUTH_MODE` is unset and it would listen beyond loopback;
  `SIE_AUTH_MODE=none` serves without authentication. Mutations of pools, admin and
  config routes also need `SIE_ADMIN_TOKEN`.
- Clients send a token as `Authorization: Bearer <token>` or
  `x-api-key: <token>`. The first `Authorization` value decides when it
  carries a token, and `x-api-key` is then ignored. When that value is empty
  or blank, `x-api-key` decides. An unreadable first value is refused, and
  `Bearer` alone counts as the token `Bearer`. From 0.14.0, a request that
  repeats `Authorization` with values that carry different tokens, include one
  the gateway cannot read, or carry a token only after the first value gets
  `401`.
- `/healthz`, `/readyz`, `/openapi.json` and `/docs` are always reachable.
  `/`, `/health` and `/ws/*` require a token unless
  `SIE_AUTH_EXEMPT_OPERATIONAL=true`.
- Tokens are compared in constant time. An unknown `SIE_AUTH_MODE`, or tokens
  set while auth is off, makes the gateway refuse every non-probe request.

### Helm chart

The chart README covers each of these in detail:

- The chart refuses to render an Ingress, `LoadBalancer` or `NodePort` gateway
  without authentication, unless you allow it explicitly.
- `sie-config` admin and read tokens are generated and kept across upgrades.
- NATS connections are authenticated per component by default.
- From 0.14.0 the gateway requires a token that the chart generates
  (`gateway.auth`), the workers require a token of their own (`workers.auth`),
  and `workers.networkPolicy` admits only the gateway to the worker ports. The
  policy needs a network plugin that enforces NetworkPolicy. Up to 0.13.0 all
  three were off by default.
- Single sign-on (`auth`) is off by default. Combine it with
  `gateway.auth.mode=none`. Callers inside the cluster then need no token, not
  even to create, change or delete pools.

### Telemetry

From 0.14.0, `sie-server` sends anonymous usage telemetry only with
`SIE_TELEMETRY_ENABLED=1`. Up to 0.13.0 it was on by default. The
[README](README.md#telemetry) lists every field.

[COMPATIBILITY.md](COMPATIBILITY.md#secure-defaults-in-0140) lists each default
that 0.14.0 changes and how to migrate.
