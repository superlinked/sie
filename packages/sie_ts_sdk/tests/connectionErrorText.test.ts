/**
 * Connection errors and warnings never carry a caught error's own text.
 *
 * fetch quotes an invalid header value in its `TypeError` message, credential
 * included, and an unparsable URL, userinfo and query included. The SDK names
 * only `error.name` and the `cause` error codes. Mirrors the Python SDK's
 * `test_transport_errors.py`, including a sweep of the sources.
 */

import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SIEClient } from "../src/client.js";
import {
  ModelLoadFailedError,
  PoolError,
  RequestError,
  SIEConnectionError,
  SIEError,
  SIEStreamError,
  ServerError,
} from "../src/errors.js";
import {
  handleError,
  throwIfEstimateUnroutable,
  throwIfInputTooLong,
  throwIfModelLoadFailed,
} from "../src/internal/parsing.js";
import { safeLabel } from "../src/internal/text.js";
import { packMessage, unpackMessage } from "../src/msgpack.js";

const mockFetch = vi.fn();
vi.stubGlobal("fetch", mockFetch);

// Stands in for text fetch quotes, such as a header value or a URL.
const ECHOED = "fake-echoed-secret";

function codedError(code: string): Error {
  return Object.assign(new Error(code), { code });
}

function leakingFailure(cause?: unknown): TypeError {
  return new TypeError(`Headers.append: "Bearer ${ECHOED}" is an invalid header value.`, { cause });
}

function expectClean(text: string): void {
  expect(text).not.toContain(ECHOED);
  expect(text).not.toContain("u:p");
  expect(text).not.toContain("token");
}

describe("connection error text", () => {
  beforeEach(() => {
    mockFetch.mockReset();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it.each([
    [
      "a permanent failure",
      codedError("ENOTFOUND"),
      "Connection failed: TypeError (ENOTFOUND)",
      "other",
    ],
    [
      "a response timeout",
      codedError("UND_ERR_HEADERS_TIMEOUT"),
      "Request timed out waiting for the response: TypeError (UND_ERR_HEADERS_TIMEOUT).",
      "timeout",
    ],
    [
      "an unparsable URL",
      codedError("ERR_INVALID_URL"),
      "Invalid request URL (TypeError).",
      "other",
    ],
  ])("names only the error type and codes for %s", async (_label, cause, prefix, kind) => {
    mockFetch.mockRejectedValue(leakingFailure(cause));
    const client = new SIEClient("http://localhost:8080");

    const error = await client.listModels().catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(SIEConnectionError);
    expect((error as SIEConnectionError).kind).toBe(kind);
    expect((error as SIEConnectionError).message.startsWith(prefix)).toBe(true);
    expectClean((error as SIEConnectionError).message);
  });

  it("names only the error type for a failure without codes", async () => {
    vi.useFakeTimers();
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    mockFetch.mockRejectedValue(leakingFailure());
    const client = new SIEClient("https://u:p@gateway.test/?token=x", { provisionTimeout: 1000 });

    const outcome = client.encode("m", { text: "hi" }).catch((caught: unknown) => caught);
    await vi.advanceTimersByTimeAsync(5000);
    const error = await outcome;

    expect(error).toBeInstanceOf(SIEConnectionError);
    expect((error as SIEConnectionError).message).toContain("TypeError");
    expectClean((error as SIEConnectionError).message);
    expect(warn).toHaveBeenCalled();
    for (const [line] of warn.mock.calls) {
      expect(String(line)).toContain("failed (SIEConnectionError)");
      expectClean(String(line));
    }
  });

  it("names only the error type when a pool cannot be created", async () => {
    mockFetch.mockRejectedValue(new Error(`socket closed after sending Bearer ${ECHOED}`));
    const client = new SIEClient("http://localhost:8080");

    const error = await client.createPool("p", { l4: 1 }).catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(PoolError);
    expect((error as PoolError).message).toBe("Failed to create pool 'p' (Error)");
  });

  it.each([
    ["ftp://u:p@gateway.test/", 'Invalid baseUrl "ftp://gateway.test":'],
    ["htps://gateway.test/v1?token=fake-token-value", 'Invalid baseUrl "htps://gateway.test":'],
    ["ftp://gateway.test:2121/\u001b[2J", 'Invalid baseUrl "ftp://gateway.test:2121":'],
    ["htps://gateway.test/?api_key=fake-key-value", 'Invalid baseUrl "htps://gateway.test":'],
    ["ftp://gateway.test/#fake-fragment", 'Invalid baseUrl "ftp://gateway.test":'],
    ["ftp://u%3Afake:s%40cret@gateway.test/", 'Invalid baseUrl "ftp://gateway.test":'],
    ["ftp://[::1]:2121/", 'Invalid baseUrl "ftp://[::1]:2121":'],
    // Characters that NFKC normalization turns into "@" or "/" stay in the userinfo.
    ["ftp://u:fake\uff20secret@gateway.test/", 'Invalid baseUrl "ftp://gateway.test":'],
    ["ftp://u:fake\u2100secret@gateway.test/", 'Invalid baseUrl "ftp://gateway.test":'],
    ["admin:fake-secret@localhost:8080", "Invalid baseUrl (not shown):"],
    ["u:p@gateway.test/?token=fake-token-value", "Invalid baseUrl (not shown):"],
    // The host and port are part of a password with an unencoded "/".
    ["https://admin:12345/fake@gateway.test", "Invalid baseUrl (not shown):"],
    ["https://u:fake-pa/ss@gateway.test", "Invalid baseUrl (not shown):"],
    // The parser drops "fake@gateway.test" with the dot segment, so the raw text is checked.
    ["https://admin:12345/fake@gateway.test/..", "Invalid baseUrl (not shown):"],
    ["http://[::1/fake", "Invalid baseUrl (not shown):"],
    // The parser accepts any run of "/" and "\" after a special scheme, none
    // included, and drops tab, CR and LF, so "admin:12345" is read as the host.
    ["https:/admin:12345/fake@gateway.test", "Invalid baseUrl (not shown):"],
    ["https:\\\\admin:12345/fake@gateway.test", "Invalid baseUrl (not shown):"],
    ["https:admin:12345/fake@gateway.test", "Invalid baseUrl (not shown):"],
    ["https:/\t/admin:12345/fake@gateway.test", "Invalid baseUrl (not shown):"],
    ["https:admin:12345//fake@gateway.test", "Invalid baseUrl (not shown):"],
    ["https:/admin:12345/fake//y@gateway.test", "Invalid baseUrl (not shown):"],
    ["https:/admin:/fake@gateway.test", "Invalid baseUrl (not shown):"],
    // The parser reads "\\" as "/" and drops a tab, so neither may follow "//".
    ["http://\\fake.gateway.test/", "Invalid baseUrl (not shown):"],
    ["http://gate\tway.test/fake", "Invalid baseUrl (not shown):"],
  ])("shows only the scheme, host and port of a rejected baseUrl %s", (baseUrl, shown) => {
    let message = "";
    try {
      new SIEClient(baseUrl);
    } catch (caught) {
      message = (caught as TypeError).message;
    }
    expect(message.startsWith(shown)).toBe(true);
    for (const secret of ["u:p", "u%3A", "admin", "12345", "fake", "token", "\u001b"]) {
      expect(message).not.toContain(secret);
    }
  });

  it("explains why a baseUrl with @ after its host is rejected, without quoting it", () => {
    expect(() => new SIEClient("https://gateway.test/fake-tenant@east")).toThrow(
      'Invalid baseUrl (not shown): "@" may appear only in the userinfo before the host. Percent-encode it as %40 in a path, query or fragment.',
    );
  });

  it("rejects a baseUrl that is not a string with a type error", () => {
    const baseUrl = new URL("http://localhost:8080") as unknown as string;
    expect(() => new SIEClient(baseUrl)).toThrow(
      'Invalid baseUrl (not shown): must be a string, e.g. "http://localhost:8080", not object.',
    );
  });

  it("cleans control characters in a server detail echoed in a pool error", async () => {
    mockFetch.mockResolvedValue(
      new Response(JSON.stringify({ detail: { message: "pool 'p\nwest' is invalid\u2028" } }), {
        status: 400,
      }),
    );
    const client = new SIEClient("http://localhost:8080");

    const error = await client.createPool("p", { l4: 1 }).catch((caught: unknown) => caught);

    expect((error as PoolError).message).toBe(
      "Failed to create pool 'p': pool 'p west' is invalid ",
    );
  });

  it("shows only validated numbers in the job result warnings", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const job = {
      id: "job-1",
      state: "succeeded",
      total_items: "\n2",
      output: {
        kind: "refs",
        chunks: [{ seq: "0\n", items: 2, state: "succeeded", ref: "http://refs.local/c0" }],
      },
    };
    mockFetch
      .mockResolvedValueOnce(new Response(JSON.stringify(job), { status: 200 }))
      .mockResolvedValueOnce(new Response(new Uint8Array([0xc1]), { status: 200 }));
    const client = new SIEClient("http://localhost:8080");

    await client.jobs.results("job-1");

    const lines = warn.mock.calls.map(([line]) => String(line));
    expect(lines.some((line) => line.includes("job job-1 chunk (seq=?)"))).toBe(true);
    expect(lines.some((line) => line.includes("incomplete"))).toBe(false);
    for (const line of lines) expect(line).not.toContain("\n");
  });

  it("cleans control characters in a pool name in its error", async () => {
    mockFetch.mockRejectedValue(new Error("socket closed"));
    const client = new SIEClient("http://localhost:8080");

    const error = await client
      .createPool("p\r\n\u0085\u2028forged", { l4: 1 })
      .catch((caught: unknown) => caught);

    expect((error as PoolError).message).toBe("Failed to create pool 'p    forged' (Error)");
  });

  it("removes bidi and format characters from a label and caps its length", () => {
    expect(safeLabel("a\u202Ab\u202Ec\u2066d\u2069e\u200Bf\u200Fg\u061Ch\uFEFFi")).toBe(
      "abcdefghi",
    );
    // Every format character goes, the word joiner and soft hyphen included.
    expect(safeLabel("a\u2060b\u00ADc")).toBe("abc");
    expect(new SIEError("a\u2060b\u00ADc").message).toBe("abc");
    expect(safeLabel("x".repeat(600))).toBe("x".repeat(512));
    expect(safeLabel("\u{1F600}".repeat(600))).toBe("\u{1F600}".repeat(512));
  });

  it("removes bidi characters from a pool name in its error", async () => {
    mockFetch.mockRejectedValue(new Error("socket closed"));
    const client = new SIEClient("http://localhost:8080");

    const error = await client
      .createPool("p\u202Edegrof\u202C", { l4: 1 })
      .catch((caught: unknown) => caught);

    expect((error as PoolError).message).toBe("Failed to create pool 'pdegrof' (Error)");
  });

  it("cleans control characters in the server version in its warning", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    mockFetch.mockResolvedValue(
      new Response(
        JSON.stringify({ id: "c", object: "chat.completion", model: "m", choices: [] }),
        {
          status: 200,
          headers: {
            "Content-Type": "application/json",
            "X-SIE-Server-Version": "99.0.0\u001b[2J\u0085",
          },
        },
      ),
    );
    const client = new SIEClient("http://localhost:8080");

    await client.chatCompletions({ model: "m", messages: [{ role: "user", content: "hi" }] });

    const lines = warn.mock.calls.map(([line]) => String(line));
    expect(lines.some((line) => line.includes("server 99.0.0 [2J ."))).toBe(true);
    for (const line of lines) {
      expect(line).not.toContain("\u001b");
      expect(line).not.toContain("\u0085");
    }
  });

  it("cleans control characters in a job id in its warnings", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const job = {
      id: "job-1",
      state: "succeeded",
      total_items: 2,
      output: {
        kind: "refs",
        chunks: [{ seq: 0, items: 2, state: "succeeded", ref: "http://refs.local/c0" }],
      },
    };
    mockFetch
      .mockResolvedValueOnce(new Response(JSON.stringify(job), { status: 200 }))
      .mockResolvedValueOnce(new Response(new Uint8Array([0xc1]), { status: 200 }));
    const client = new SIEClient("http://localhost:8080");

    await client.jobs.results("job-1\u001b[2J\u2029");

    const lines = warn.mock.calls.map(([line]) => String(line));
    expect(lines.some((line) => line.includes("job job-1 [2J  chunk (seq=0)"))).toBe(true);
    expect(lines.some((line) => line.includes("job job-1 [2J  results are incomplete"))).toBe(true);
    for (const line of lines) {
      expect(line).not.toContain("\u001b");
      expect(line).not.toContain("\u2029");
    }
  });

  it("does not quote a payload-store ref it cannot read", async () => {
    const client = new SIEClient("http://localhost:8080");
    const readRef = (
      client as unknown as { readRef(ref: string): Promise<Uint8Array> }
    ).readRef.bind(client);

    const error = await readRef(`s3://bucket/chunk?signature=${ECHOED}`).catch(
      (caught: unknown) => caught,
    );

    expect(error).toBeInstanceOf(RequestError);
    expect((error as RequestError).message).toBe(
      "cannot retrieve a payload-store ref that is not an http(s) URL",
    );
  });
});

// Server text with a line break, a line separator, an escape sequence, a bidi
// override and a C1 character, and the same text as it may appear in a
// message: each control or separator character becomes a space, and the bidi
// override is removed.
const FORGED = "line one\nline\u2028two\u001b[2J\u202Eowt\u0085";
const CLEANED = "line one line two [2Jowt ";

function jsonResponse(body: unknown, status: number, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), { status, headers });
}

function sseResponse(payloads: unknown[]): Response {
  const text = payloads.map((payload) => `data: ${JSON.stringify(payload)}\n\n`).join("");
  return new Response(`${text}data: [DONE]\n\n`, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

async function thrown(run: () => Promise<unknown>): Promise<Error> {
  try {
    await run();
  } catch (caught) {
    return caught as Error;
  }
  throw new Error("nothing was thrown");
}

async function drain(stream: AsyncIterable<unknown>): Promise<void> {
  for await (const _ of stream) {
    // Only the error matters.
  }
}

describe("server text in errors", () => {
  beforeEach(() => {
    mockFetch.mockReset();
  });

  it.each([
    ["SIEError", () => new SIEError(FORGED)],
    ["RequestError", () => new RequestError(FORGED, "BAD", 400)],
    ["ServerError", () => new ServerError(FORGED, "BAD", 500)],
    ["SIEStreamError", () => new SIEStreamError(FORGED)],
    ["ModelLoadFailedError", () => new ModelLoadFailedError(FORGED, { model: "m" })],
  ])("cleans control and bidi characters in a %s message", (_name, build) => {
    expect(build().message).toBe(CLEANED);
  });

  it("cleans control and bidi characters in an unsupported dtype in its error", () => {
    const packed = packMessage({
      nd: true,
      type: `<x${FORGED}`,
      shape: [1],
      data: new Uint8Array(4),
    });

    expect(() => unpackMessage(packed)).toThrow(new Error(`Unsupported numpy dtype: <x${CLEANED}`));
  });

  it("keeps words apart where a control or separator character was", () => {
    expect(new SIEError("line one\nline two").message).toBe("line one line two");
    expect(safeLabel("tenant\tone\u2028two")).toBe("tenant one two");
  });

  it("caps an error message", () => {
    expect(new SIEError("x".repeat(5000)).message).toBe("x".repeat(2048));
  });

  it.each([
    [
      "a model load failure",
      () =>
        throwIfModelLoadFailed(
          jsonResponse({ detail: { code: "MODEL_LOAD_FAILED", message: FORGED } }, 502),
        ),
    ],
    [
      "an input that is too long",
      () =>
        throwIfInputTooLong(
          jsonResponse({ detail: { code: "INPUT_TOO_LONG", message: FORGED } }, 400),
        ),
    ],
    [
      "an estimate that cannot be priced",
      () =>
        throwIfEstimateUnroutable(
          jsonResponse({ detail: { code: "QUEUE_UNAVAILABLE", message: FORGED } }, 503),
        ),
    ],
    [
      "a detail object",
      () => handleError(jsonResponse({ detail: { code: "BAD", message: FORGED } }, 400)),
    ],
    ["a detail string", () => handleError(jsonResponse({ detail: FORGED }, 400))],
    ["a top-level message", () => handleError(jsonResponse({ message: FORGED }, 500))],
  ])("cleans control and bidi characters in %s", async (_label, run) => {
    expect((await thrown(run)).message).toBe(CLEANED);
  });

  it("cleans control and bidi characters in a chat stream error", async () => {
    mockFetch.mockResolvedValueOnce(sseResponse([{ choices: [], error: { message: FORGED } }]));
    const client = new SIEClient("http://localhost:8080");

    const error = await thrown(() =>
      drain(client.streamChatCompletions({ model: "m", messages: [] })),
    );

    expect(error).toBeInstanceOf(SIEStreamError);
    expect(error.message).toBe(CLEANED);
  });

  it("cleans control and bidi characters in a generate stream error", async () => {
    mockFetch.mockResolvedValueOnce(sseResponse([{ error: { message: FORGED, code: "x" } }]));
    const client = new SIEClient("http://localhost:8080");

    const error = await thrown(() => drain(client.streamGenerate("m", "hi", { maxNewTokens: 1 })));

    expect(error).toBeInstanceOf(SIEStreamError);
    expect(error.message).toBe(CLEANED);
  });

  it("cleans control and bidi characters in a failed response event", async () => {
    mockFetch.mockResolvedValueOnce(
      sseResponse([{ type: "response.failed", response: { error: { message: FORGED } } }]),
    );
    const client = new SIEClient("http://localhost:8080");

    const error = await thrown(() => drain(client.streamResponses({ model: "m", input: "hi" })));

    expect(error).toBeInstanceOf(SIEStreamError);
    expect(error.message).toBe(CLEANED);
  });

  it("uses a default message for a stream error whose message is not text", async () => {
    mockFetch.mockResolvedValueOnce(sseResponse([{ error: { message: { forged: FORGED } } }]));
    const client = new SIEClient("http://localhost:8080");

    const error = await thrown(() => drain(client.streamGenerate("m", "hi", { maxNewTokens: 1 })));

    expect(error).toBeInstanceOf(SIEStreamError);
    expect(error.message).toBe("stream error");
  });

  it("cleans control and line separator characters in a job that is not terminal", async () => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({ id: "job-1", state: "running\u2028\u2029", total_items: 1 }, 200),
    );
    const client = new SIEClient("http://localhost:8080");

    const error = await thrown(() => client.jobs.results("job-1\u001b[2J\u202E"));

    expect(error).toBeInstanceOf(RequestError);
    expect(error.message.startsWith('job job-1 [2J is "running  ", not terminal;')).toBe(true);
  });

  it("names the status of a pool error whose detail is not text", async () => {
    mockFetch.mockResolvedValueOnce(jsonResponse({ detail: { message: { forged: true } } }, 400));
    const client = new SIEClient("http://localhost:8080");

    const error = await thrown(() => client.createPool("p", { l4: 1 }));

    expect(error).toBeInstanceOf(PoolError);
    expect(error.message).toBe("Failed to create pool 'p': HTTP 400");
  });

  it("does not quote a pool error body without a detail message", async () => {
    mockFetch.mockResolvedValueOnce(jsonResponse({ other: "fake-body-secret" }, 409));
    const client = new SIEClient("http://localhost:8080");

    const error = await thrown(() => client.createPool("p", { l4: 1 }));

    expect(error).toBeInstanceOf(PoolError);
    expect(error.message).toBe("Failed to create pool 'p': HTTP 409");
  });
});

// --- Source sweep -----------------------------------------------------------
//
// The sources are parsed with the TypeScript compiler, so a template span with
// nested braces, a `+` concatenation or a console argument is read as code. A
// sink is a template span, an operand of a `+` that builds a string, a console
// argument, or the first argument of an `...Error` constructor.

/** Names that hold a caught error when nothing in scope declares them. */
const ERROR_NAMES = new Set(["error", "err", "e", "ex", "cause", "caught", "reason", "lastError"]);
const URL_NAMES = new Set(["url", "ref", "wsUrl", "location", "baseUrl"]);
/** Error properties that carry no text quoted from elsewhere. */
const SAFE_ERROR_PROPERTIES = new Set(["name", "code", "kind", "status", "statusCode"]);
const TEXT_PROPERTIES = new Set(["message", "stack"]);
/**
 * Properties of a parsed URL that hold only what the parser read as its
 * origin. In `https:/admin:12345/x@host` that is `https://admin:12345`, so they
 * are allowed only inside the origin formatters, which check the raw text.
 */
const URL_ORIGIN_PROPERTIES = new Set(["protocol", "host", "hostname", "port", "origin"]);
/**
 * Calls whose result is only a URL origin, so a URL given to them is not
 * flagged. A caught error's text given to them still is. `safeLabel` is not
 * one: it removes control characters but keeps printable userinfo, a query or
 * an error's text.
 */
const ORIGIN_FORMATTERS = new Set(["urlOriginForLogging", "urlOriginForMessage"]);

type SinkKind = "text" | "console" | "constructor";

function unwrap(node: ts.Expression): ts.Expression {
  let current = node;
  while (
    ts.isParenthesizedExpression(current) ||
    ts.isAsExpression(current) ||
    ts.isNonNullExpression(current) ||
    ts.isTypeAssertionExpression(current)
  ) {
    current = current.expression;
  }
  return current;
}

/** Whether `node` is inside the body of `urlOriginForLogging` or `urlOriginForMessage`. */
function insideOriginFormatter(node: ts.Node): boolean {
  for (let scope: ts.Node | undefined = node.parent; scope; scope = scope.parent) {
    if (ts.isFunctionDeclaration(scope) && scope.name && ORIGIN_FORMATTERS.has(scope.name.text)) {
      return true;
    }
  }
  return false;
}

/** Whether `type` is absent, `unknown` or `any`, as a caught error's type is. */
function isUntyped(type: ts.TypeNode | undefined): boolean {
  return (
    !type || type.kind === ts.SyntaxKind.UnknownKeyword || type.kind === ts.SyntaxKind.AnyKeyword
  );
}

/** Whether `type` names an `...Error` class, alone or in a union. */
function namesAnError(type: ts.TypeNode | undefined): boolean {
  if (!type) return false;
  let found = false;
  const visit = (node: ts.Node): void => {
    if (ts.isTypeReferenceNode(node) && node.typeName.getText().endsWith("Error")) found = true;
    ts.forEachChild(node, visit);
  };
  visit(type);
  return found;
}

/** The element of a destructuring pattern that binds `name`, at any depth. */
function bindingIn(pattern: ts.BindingName, name: string): ts.BindingElement | undefined {
  if (ts.isIdentifier(pattern)) return undefined;
  for (const element of pattern.elements) {
    if (ts.isOmittedExpression(element)) continue;
    if (ts.isIdentifier(element.name)) {
      if (element.name.text === name) return element;
    } else {
      const nested = bindingIn(element.name, name);
      if (nested) return nested;
    }
  }
  return undefined;
}

/** The declaration of `name` in `scope`: a variable, a parameter, or a destructured element. */
function declarationIn(scope: ts.Node, name: string): ts.Node | undefined {
  const declared = (decl: ts.VariableDeclaration | ts.ParameterDeclaration) =>
    ts.isIdentifier(decl.name) && decl.name.text === name ? decl : bindingIn(decl.name, name);
  const variable = (list: ts.VariableDeclarationList | undefined) => {
    for (const decl of list?.declarations ?? []) {
      const found = declared(decl);
      if (found) return found;
    }
    return undefined;
  };
  if (ts.isCatchClause(scope)) {
    const decl = scope.variableDeclaration;
    const found = decl && declared(decl);
    if (found) return found;
  }
  if (ts.isFunctionLike(scope)) {
    for (const param of scope.parameters) {
      const found = declared(param);
      if (found) return found;
    }
  }
  if (ts.isForStatement(scope) || ts.isForOfStatement(scope) || ts.isForInStatement(scope)) {
    const init = scope.initializer;
    if (init && ts.isVariableDeclarationList(init)) return variable(init);
  }
  if (
    ts.isBlock(scope) ||
    ts.isSourceFile(scope) ||
    ts.isCaseClause(scope) ||
    ts.isDefaultClause(scope)
  ) {
    for (const statement of scope.statements) {
      if (ts.isVariableStatement(statement)) {
        const found = variable(statement.declarationList);
        if (found) return found;
      }
    }
  }
  return undefined;
}

function isCatchCallback(fn: ts.Node): boolean {
  const call = fn.parent;
  if (!call || !ts.isCallExpression(call) || !ts.isPropertyAccessExpression(call.expression))
    return false;
  const method = call.expression.name.text;
  return (
    (method === "catch" && call.arguments[0] === fn) ||
    (method === "then" && call.arguments[1] === fn)
  );
}

/** Whether `node` holds a caught error, resolved through the scopes that enclose it. */
function isErrorValue(node: ts.Expression, depth = 0): boolean {
  const expr = unwrap(node);
  if (!ts.isIdentifier(expr) || depth > 8) return false;
  const name = expr.text;
  for (let scope: ts.Node | undefined = expr.parent; scope; scope = scope.parent) {
    const decl = declarationIn(scope, name);
    if (!decl) continue;
    if (ts.isVariableDeclaration(decl) && ts.isCatchClause(decl.parent)) return true;
    if (ts.isParameter(decl)) {
      if (isCatchCallback(decl.parent) || namesAnError(decl.type)) return true;
      return ERROR_NAMES.has(name) && isUntyped(decl.type);
    }
    if (ts.isVariableDeclaration(decl)) {
      if (namesAnError(decl.type)) return true;
      if (valuesOf(expr).some((value) => isErrorValue(value, depth + 1))) return true;
      if (decl.initializer) return false;
      return ERROR_NAMES.has(name) && isUntyped(decl.type);
    }
    // A destructured element is a property of a value, not the value.
    return false;
  }
  return ERROR_NAMES.has(name);
}

/** The declaration of the variable `node` names, resolved through the enclosing scopes. */
function declarationOf(node: ts.Identifier): ts.Node | undefined {
  for (let scope: ts.Node | undefined = node.parent; scope; scope = scope.parent) {
    const decl = declarationIn(scope, node.text);
    if (decl) return decl;
  }
  return undefined;
}

const ASSIGNMENTS = new Set([
  ts.SyntaxKind.EqualsToken,
  ts.SyntaxKind.PlusEqualsToken,
  ts.SyntaxKind.QuestionQuestionEqualsToken,
  ts.SyntaxKind.BarBarEqualsToken,
]);

/**
 * The values the variable `node` names may hold: its initializer and the right
 * side of every assignment to it in the scope that declares it.
 */
function valuesOf(node: ts.Identifier): ts.Expression[] {
  const decl = declarationOf(node);
  if (!decl || !ts.isVariableDeclaration(decl)) return [];
  const values = decl.initializer ? [decl.initializer] : [];
  const visit = (child: ts.Node): void => {
    if (
      ts.isBinaryExpression(child) &&
      ASSIGNMENTS.has(child.operatorToken.kind) &&
      ts.isIdentifier(child.left) &&
      child.left.text === node.text
    ) {
      values.push(child.right);
    }
    ts.forEachChild(child, visit);
  };
  visit(decl.parent.parent.parent ?? decl);
  return values;
}

/**
 * Whether the destructured `element` takes text from a caught error, as
 * `const { message } = err` and `catch ({ message })` do.
 */
function destructuresErrorText(element: ts.BindingElement): boolean {
  let outer: ts.BindingElement = element;
  while (ts.isBindingElement(outer.parent.parent)) outer = outer.parent.parent;
  const property = (outer.propertyName ?? outer.name).getText();
  if (SAFE_ERROR_PROPERTIES.has(property) && outer === element) return false;
  const root = outer.parent.parent;
  if (ts.isVariableDeclaration(root)) {
    if (ts.isCatchClause(root.parent)) return true;
    return root.initializer !== undefined && isErrorValue(root.initializer);
  }
  return ts.isParameter(root) && (isCatchCallback(root.parent) || namesAnError(root.type));
}

/**
 * Whether `node` evaluates to text that holds a raw URL, through a template, a
 * concatenation, a call on it or a variable assigned from one.
 */
function carriesUrl(node: ts.Expression, depth = 0): boolean {
  const expr = unwrap(node);
  if (depth > 8) return false;
  if (isUrlName(expr)) return true;
  if (ts.isIdentifier(expr)) return valuesOf(expr).some((value) => carriesUrl(value, depth + 1));
  if (ts.isTemplateExpression(expr)) {
    return expr.templateSpans.some((span) => carriesUrl(span.expression, depth + 1));
  }
  if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.PlusToken) {
    return carriesUrl(expr.left, depth + 1) || carriesUrl(expr.right, depth + 1);
  }
  if (ts.isConditionalExpression(expr)) {
    return carriesUrl(expr.whenTrue, depth + 1) || carriesUrl(expr.whenFalse, depth + 1);
  }
  if (ts.isPropertyAccessExpression(expr)) {
    if (URL_ORIGIN_PROPERTIES.has(expr.name.text) && insideOriginFormatter(expr)) return false;
    return carriesUrl(expr.expression, depth + 1);
  }
  if (ts.isCallExpression(expr)) {
    if (ts.isIdentifier(expr.expression) && ORIGIN_FORMATTERS.has(expr.expression.text))
      return false;
    return (
      carriesUrl(expr.expression, depth + 1) ||
      expr.arguments.some((arg) => carriesUrl(arg, depth + 1))
    );
  }
  if (ts.isNewExpression(expr)) {
    return (expr.arguments ?? []).some((arg) => carriesUrl(arg, depth + 1));
  }
  return false;
}

/**
 * Whether `node` evaluates to a caught error's text: its `message` or `stack`,
 * the error itself, or a template, concatenation, `String()` or variable
 * built from one. `error.name` and the other safe properties do not count.
 */
function carriesErrorText(node: ts.Expression, depth = 0): boolean {
  const expr = unwrap(node);
  if (depth > 8) return false;
  if (ts.isPropertyAccessExpression(expr)) {
    const property = expr.name.text;
    if (isErrorValue(expr.expression)) {
      return TEXT_PROPERTIES.has(property) || !SAFE_ERROR_PROPERTIES.has(property);
    }
    return carriesErrorText(expr.expression, depth + 1);
  }
  if (ts.isIdentifier(expr)) {
    if (isErrorValue(expr)) return true;
    const decl = declarationOf(expr);
    if (decl && ts.isBindingElement(decl)) return destructuresErrorText(decl);
    return valuesOf(expr).some((value) => carriesErrorText(value, depth + 1));
  }
  if (ts.isTemplateExpression(expr)) {
    return expr.templateSpans.some((span) => carriesErrorText(span.expression, depth + 1));
  }
  if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.PlusToken) {
    return carriesErrorText(expr.left, depth + 1) || carriesErrorText(expr.right, depth + 1);
  }
  if (ts.isConditionalExpression(expr)) {
    return (
      carriesErrorText(expr.whenTrue, depth + 1) || carriesErrorText(expr.whenFalse, depth + 1)
    );
  }
  if (ts.isCallExpression(expr)) {
    const callee = expr.expression.getText();
    if (callee === "String" || callee === "JSON.stringify") {
      return expr.arguments.some((arg) => carriesErrorText(arg, depth + 1));
    }
    // A method call on a value, such as `detail.trim()`, keeps its text, and
    // so does a function given that text, such as `safeLabel(err.message)`.
    // An error itself passed to a function is not assumed to come back as text.
    return (
      carriesErrorText(expr.expression, depth + 1) ||
      expr.arguments.some((arg) => !isErrorValue(arg) && carriesErrorText(arg, depth + 1))
    );
  }
  return false;
}

function isUrlName(node: ts.Expression): boolean {
  const expr = unwrap(node);
  if (ts.isIdentifier(expr)) return URL_NAMES.has(expr.text);
  return (
    ts.isPropertyAccessExpression(expr) &&
    expr.expression.kind === ts.SyntaxKind.ThisKeyword &&
    URL_NAMES.has(expr.name.text)
  );
}

function isStringy(node: ts.Expression): boolean {
  const expr = unwrap(node);
  if (
    ts.isStringLiteral(expr) ||
    ts.isNoSubstitutionTemplateLiteral(expr) ||
    ts.isTemplateExpression(expr)
  ) {
    return true;
  }
  return isStringConcatenation(expr);
}

function isStringConcatenation(node: ts.Node): node is ts.BinaryExpression {
  return (
    ts.isBinaryExpression(node) &&
    node.operatorToken.kind === ts.SyntaxKind.PlusToken &&
    (isStringy(node.left) || isStringy(node.right))
  );
}

/** The operands of an `a + b + c` chain, left to right. */
function concatenationOperands(node: ts.Expression): ts.Expression[] {
  const expr = unwrap(node);
  if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.PlusToken) {
    return [...concatenationOperands(expr.left), ...concatenationOperands(expr.right)];
  }
  return [expr];
}

/** The nearest ancestor of `node` that is not a parenthesis. */
function unwrapParent(node: ts.Node): ts.Node {
  let current = node;
  while (ts.isParenthesizedExpression(current)) current = current.parent;
  return current;
}

function sinks(node: ts.Node): Array<[ts.Expression, SinkKind, boolean]> {
  if (ts.isTemplateExpression(node)) {
    // A URL may open a template that builds a request URL, whose text has no
    // whitespace. It never appears inside a message.
    const buildsUrl =
      node.head.text === "" && node.templateSpans.every((span) => !/\s/.test(span.literal.text));
    return node.templateSpans.map((span, index) => [
      span.expression,
      "text",
      index === 0 && buildsUrl,
    ]);
  }
  if (isStringConcatenation(node)) {
    // The whole `a + b + c` chain is one sink, read from its outermost `+`.
    const parent = node.parent;
    if (
      ts.isParenthesizedExpression(parent)
        ? isStringConcatenation(unwrapParent(parent))
        : isStringConcatenation(parent)
    ) {
      return [];
    }
    const operands = concatenationOperands(node);
    // As for a template, a URL may open a concatenation that builds a request
    // URL, whose literal text has no whitespace.
    const buildsUrl =
      !isStringy(operands[0] as ts.Expression) &&
      operands.slice(1).every((operand) => !isStringy(operand) || !/\s/.test(operand.getText()));
    return operands.map((operand, index) => [operand, "text", index === 0 && buildsUrl]);
  }
  if (ts.isCallExpression(node)) {
    const callee = node.expression;
    if (ts.isPropertyAccessExpression(callee) && callee.expression.getText() === "console") {
      return node.arguments.map((arg) => [arg, "console", false]);
    }
  }
  if (
    ts.isNewExpression(node) &&
    node.expression.getText().endsWith("Error") &&
    node.arguments?.[0]
  ) {
    return [[node.arguments[0], "constructor", false]];
  }
  return [];
}

function leaksIn(
  sink: ts.Expression,
  kind: SinkKind,
  urlAllowed: boolean,
  found: Set<string>,
): void {
  const errorRule = kind === "console" ? "console argument" : "error text";
  const visit = (node: ts.Node): void => {
    if (!ts.isExpression(node)) {
      ts.forEachChild(node, visit);
      return;
    }
    const expr = unwrap(node);
    // A nested template or concatenation is a sink of its own. The sink
    // itself is compared unwrapped, so `console.warn((`${url}`))` is still
    // read as a console argument.
    // It may still build a URL, which then reaches this sink.
    if (expr !== unwrap(sink) && (ts.isTemplateExpression(expr) || isStringConcatenation(expr))) {
      if (!urlAllowed && carriesUrl(expr)) found.add("raw URL");
      return;
    }
    if (
      ts.isCallExpression(expr) &&
      ts.isIdentifier(expr.expression) &&
      ORIGIN_FORMATTERS.has(expr.expression.text)
    ) {
      // An origin formatter hides a URL's userinfo, path and query, but a
      // caught error's text given to it could still come back as a "host".
      if (expr.arguments.some((arg) => carriesErrorText(arg))) found.add("error message");
      return;
    }
    if (ts.isTypeOfExpression(expr)) return;
    if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.InstanceOfKeyword)
      return;
    if (isUrlName(expr)) {
      if (!urlAllowed) found.add("raw URL");
      return;
    }
    if (ts.isPropertyAccessExpression(expr)) {
      const property = expr.name.text;
      if (TEXT_PROPERTIES.has(property)) {
        if (kind !== "constructor" || isErrorValue(expr.expression)) found.add("error message");
        return;
      }
      if (isErrorValue(expr.expression)) {
        if (!SAFE_ERROR_PROPERTIES.has(property)) found.add(errorRule);
        return;
      }
      if (URL_ORIGIN_PROPERTIES.has(property) && insideOriginFormatter(expr)) return;
      visit(expr.expression);
      return;
    }
    if (ts.isIdentifier(expr)) {
      if (isErrorValue(expr)) found.add(errorRule);
      else if (carriesErrorText(expr)) found.add("error message");
      else if (!urlAllowed && carriesUrl(expr)) found.add("raw URL");
      return;
    }
    ts.forEachChild(expr, visit);
  };
  visit(sink);
}

function leaks(source: string): string[] {
  const file = ts.createSourceFile("swept.ts", source, ts.ScriptTarget.Latest, true);
  const found = new Set<string>();
  const visit = (node: ts.Node): void => {
    for (const [sink, kind, urlAllowed] of sinks(node)) leaksIn(sink, kind, urlAllowed, found);
    ts.forEachChild(node, visit);
  };
  visit(file);
  return [...found];
}

function sourceFiles(directory: string): string[] {
  return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) return sourceFiles(path);
    return entry.name.endsWith(".ts") ? [path] : [];
  });
}

const SRC = fileURLToPath(new URL("../src/", import.meta.url));

/**
 * Writes to an error's `message` after it is built, which would skip the
 * cleaning in the `SIEError` constructor: `error.message = ...`,
 * `error["message"] = ...`, `Object.defineProperty(error, "message", ...)` or
 * `Object.assign(error, { message })`. The target is `this`, a caught error, or
 * a variable that holds a `new ...Error(...)`. `Object.assign` from anything
 * but an object literal without `message` counts too.
 */
function messageWrites(source: string): string[] {
  const file = ts.createSourceFile("swept.ts", source, ts.ScriptTarget.Latest, true);
  const found: string[] = [];
  const builtError = (node: ts.Expression) =>
    ts.isNewExpression(node) && node.expression.getText().endsWith("Error");
  const isError = (node: ts.Expression | undefined) => {
    if (node === undefined) return false;
    const expr = unwrap(node);
    if (expr.kind === ts.SyntaxKind.ThisKeyword || builtError(expr) || isErrorValue(expr)) {
      return true;
    }
    return ts.isIdentifier(expr) && valuesOf(expr).some((value) => builtError(unwrap(value)));
  };
  const namesMessage = (node: ts.Node) =>
    (ts.isPropertyAccessExpression(node) && node.name.text === "message") ||
    (ts.isElementAccessExpression(node) &&
      ts.isStringLiteralLike(node.argumentExpression) &&
      node.argumentExpression.text === "message");
  const visit = (node: ts.Node): void => {
    if (
      ts.isBinaryExpression(node) &&
      ASSIGNMENTS.has(node.operatorToken.kind) &&
      (ts.isPropertyAccessExpression(node.left) || ts.isElementAccessExpression(node.left)) &&
      namesMessage(node.left) &&
      isError(node.left.expression)
    ) {
      found.push(node.getText());
    }
    if (
      ts.isCallExpression(node) &&
      node.expression.getText().endsWith("defineProperty") &&
      isError(node.arguments[0]) &&
      node.arguments.some((arg) => ts.isStringLiteralLike(arg) && arg.text === "message")
    ) {
      found.push(node.getText());
    }
    if (
      ts.isCallExpression(node) &&
      node.expression.getText().endsWith("assign") &&
      isError(node.arguments[0]) &&
      node.arguments
        .slice(1)
        .some(
          (arg) =>
            !ts.isObjectLiteralExpression(arg) ||
            arg.properties.some((property) => property.name?.getText() === "message"),
        )
    ) {
      found.push(node.getText());
    }
    ts.forEachChild(node, visit);
  };
  visit(file);
  return found;
}

/** The classes declared in `source` that do not extend `SIEError`, directly or through another. */
function classesOutsideSIEError(source: string): string[] {
  const file = ts.createSourceFile("errors.ts", source, ts.ScriptTarget.Latest, true);
  const bases = new Map<string, string>();
  for (const statement of file.statements) {
    if (!ts.isClassDeclaration(statement) || !statement.name) continue;
    bases.set(
      statement.name.text,
      statement.heritageClauses?.[0]?.types[0]?.expression.getText() ?? "",
    );
  }
  return [...bases.keys()].filter((name) => {
    if (name === "SIEError") return false;
    let root = name;
    for (let hops = 0; root !== "SIEError" && bases.has(root) && hops < 20; hops += 1) {
      root = bases.get(root) ?? "";
    }
    return root !== "SIEError";
  });
}

describe("source sweep", () => {
  it.each(sourceFiles(SRC).map((path) => [path.slice(SRC.length)]))(
    "%s puts no error text or raw URL into a message or warning",
    (relative) => {
      expect(leaks(readFileSync(join(SRC, relative), "utf8"))).toEqual([]);
    },
  );

  it.each([
    [
      "message",
      "throw new SIEConnectionError(`Connection failed: ${error.message}`);",
      "error message",
    ],
    [
      "conditional message",
      "throw new X(`failed: ${err instanceof Error ? err.message : 'x'}`);",
      "error message",
    ],
    [
      "message behind nested braces",
      "throw new X(`failed: ${describe({ a: 1 }, err.message)}`);",
      "error message",
    ],
    ["concatenated message", 'throw new X("failed: " + error.message);', "error message"],
    [
      "aliased message",
      "try { run(); } catch (error) { const detail = error.message; throw new X(`failed: ${detail}`); }",
      "error message",
    ],
    [
      "aliased String()",
      "try { run(); } catch (error) { const detail = String(error).trim(); console.warn(detail); }",
      "error message",
    ],
    [
      "safeLabel of a message",
      "console.warn(`failed: ${safeLabel(error.message)}`);",
      "error message",
    ],
    ["safeLabel of a URL", 'console.warn("Endpoint:", safeLabel(url));', "raw URL"],
    ["parenthesized URL template", "console.warn((`${url}`));", "raw URL"],
    [
      "URL built by concatenation then logged",
      'const endpoint = baseUrl + "/health"; console.warn(endpoint);',
      "raw URL",
    ],
    [
      "URL built by a template then logged",
      "const endpoint = `${baseUrl}/health`; console.warn(endpoint);",
      "raw URL",
    ],
    ["stack", "console.warn(`failed: ${error.stack}`);", "error message"],
    ["constructor message", "throw new SIEError(err.message);", "error message"],
    ["String()", "throw new X(`failed: ${String(error)}`);", "error text"],
    ["toString()", "throw new X(`failed: ${error.toString()}`);", "error text"],
    ["bare error", "throw new X(`failed: ${err}`);", "error text"],
    [
      "caught",
      "run().catch((caught: unknown) => { throw new X(`failed: ${caught}`); });",
      "error text",
    ],
    ["reason", "try { run(); } catch (reason) { throw new X(`failed: ${reason}`); }", "error text"],
    [
      "any catch name",
      "try { run(); } catch (problem) { const p = problem; throw new X(`${p}`); }",
      "error text",
    ],
    [
      "typed error",
      "function f(failure: SIEError) { console.warn(`failed: ${failure}`); }",
      "error text",
    ],
    ["ref", "throw new RequestError(`cannot read ${JSON.stringify(ref)}`);", "raw URL"],
    ["url", 'throw new TypeError(`Invalid baseUrl "${url}"`);', "raw URL"],
    ["base URL", "console.warn(`connecting to ${this.baseUrl}`);", "raw URL"],
    ["URL opening a message", "throw new TypeError(`${url} is not a valid baseUrl`);", "raw URL"],
    [
      "URL assigned and thrown later",
      "const shown = `${baseUrl}`; throw new TypeError(`Invalid baseUrl ${shown}`);",
      "raw URL",
    ],
    [
      "URL message assigned and thrown later",
      "const message = `${url}`.trim(); throw new TypeError(message);",
      "raw URL",
    ],
    ["console argument", 'console.warn("request failed", error);', "console argument"],
    ["bare console argument", "console.warn(error);", "console argument"],
    ["ex", 'try { run(); } catch (ex) { console.warn("failed", ex); }', "console argument"],
    [
      "safeLabel of a message, aliased",
      "try { run(); } catch (err) { const d = safeLabel(err.message); console.warn(d); }",
      "error message",
    ],
    [
      "message assigned after the declaration",
      'let d = ""; try { run(); } catch (e) { d = e.message; } console.warn(`failed: ${d}`);',
      "error message",
    ],
    [
      "destructured message",
      "try { run(); } catch (err) { const { message } = err; console.warn(message); }",
      "error message",
    ],
    [
      "destructured catch binding",
      "try { run(); } catch ({ message }) { throw new X(`failed: ${message}`); }",
      "error message",
    ],
    [
      "URL built inside a message",
      "console.warn(`calling ${new URL(`${this.baseUrl}/v1`).href}`);",
      "raw URL",
    ],
    [
      "URL concatenated inside String()",
      'console.warn("x", String(this.baseUrl + "/v1"));',
      "raw URL",
    ],
    [
      "URL object logged",
      "const u = new URL(`${baseUrl}/v1`); console.warn(`calling ${u.href}`);",
      "raw URL",
    ],
    [
      "URL assigned after the declaration",
      'let target = ""; target = `${baseUrl}/v1`; console.warn(target);',
      "raw URL",
    ],
    [
      "origin of a message",
      "console.warn(`failed for ${urlOriginForLogging(error.message)}`);",
      "error message",
    ],
    [
      "parsed origin outside an origin formatter",
      'throw new TypeError(`Invalid baseUrl "${new URL(url).origin}"`);',
      "raw URL",
    ],
    [
      "parsed host outside an origin formatter",
      "function o(url: string) { const parsed = new URL(url); return `${parsed.protocol}//${parsed.host}`; }",
      "raw URL",
    ],
  ])("flags a planted %s", (_label, planted, rule) => {
    expect(leaks(planted)).toContain(rule);
  });

  it("cleans every SDK error message once, in the SIEError constructor", () => {
    const source = readFileSync(join(SRC, "errors.ts"), "utf8");
    expect(source).toMatch(
      /class SIEError extends Error \{\s*constructor\(message: string\) \{\s*super\(safeMessage\(message\)\);/,
    );
    expect(classesOutsideSIEError(source)).toEqual([]);
  });

  it.each(sourceFiles(SRC).map((path) => [path.slice(SRC.length)]))(
    "%s never sets an error message after the error is built",
    (relative) => {
      expect(messageWrites(readFileSync(join(SRC, relative), "utf8"))).toEqual([]);
    },
  );

  it.each([
    ["assignment", "error.message = `${detail}`;"],
    ["defineProperty", 'Object.defineProperty(this, "message", { value: detail });'],
    [
      "assignment on a local error",
      'const e = new SIEStreamError("x"); e.message = chunk.error.message; throw e;',
    ],
    [
      "defineProperty on a local error",
      'const e = new SIEStreamError("x"); Object.defineProperty(e, "message", { value: text }); throw e;',
    ],
    [
      "Object.assign on a local error",
      'const e = new SIEStreamError("x"); Object.assign(e, { message }); throw e;',
    ],
    [
      "element assignment on a local error",
      'const e = new SIEStreamError("x"); e["message"] = text; throw e;',
    ],
  ])("flags a planted message %s", (_label, planted) => {
    expect(messageWrites(planted)).toHaveLength(1);
  });

  it("accepts a message field on a value that is not an error", () => {
    expect(messageWrites("const detail: Detail = {}; detail.message = text;")).toEqual([]);
  });

  it("flags an error class that does not extend SIEError", () => {
    const planted = [
      "export class SIEError extends Error {}",
      "export class RequestError extends SIEError {}",
      "export class RateError extends RequestError {}",
      "export class RawError extends Error {}",
      "export class LooseError {}",
    ].join("\n");
    expect(classesOutsideSIEError(planted)).toEqual(["RawError", "LooseError"]);
  });

  it("accepts the error name, codes, a request URL and a local text", () => {
    const clean = [
      "const url = `${this.baseUrl}${path}`;",
      "throw new SIEConnectionError(`Connection failed (${error.name})`);",
      'const detail = `${error.name} (${codes.join(", ")})`;',
      "// a comment may say ${error.message}",
      "console.warn(`[SIE SDK] Connection to ${urlOriginForLogging(this.baseUrl)} failed (${err.name})`);",
      "const shape = `${error instanceof Error ? error.name : typeof error}`;",
      'throw new SIEError("failed", { cause: error });',
      "function f(response: R) { const reason = ` (${response.detail})`; throw new X(`job ${reason}`); }",
      'function g(record: R) { const error = record.error; return new SIEStreamError(error?.message ?? "x"); }',
      "function h(value: unknown) { throw new X(`not a number: ${JSON.stringify(value)}`); }",
      'const resolved = new URL(location, `${baseUrl.replace(/\\/$/, "")}/`);',
      "const target = `${this.baseUrl}${path}`; console.warn(`retrying ${urlOriginForLogging(target)}`);",
      'async function h1() { const endpoint = baseUrl + "/health"; await fetch(endpoint); }',
      "async function h2() { const endpoint = `${baseUrl}/health`; await fetch(endpoint); }",
      "function h3(error: unknown) { const shape = error instanceof Error ? error.name : typeof error; console.warn(`failed (${shape})`); }",
      "try { run(); } catch (err) { const { name } = err; console.warn(`failed (${name})`); }",
      'let shape = ""; try { run(); } catch (e) { shape = e.name; } console.warn(`failed (${shape})`);',
      "function urlOriginForMessage(url: string) { const parsed = new URL(url); return `${parsed.protocol}//${parsed.host}`; }",
    ].join("\n");
    expect(leaks(clean)).toEqual([]);
  });
});
