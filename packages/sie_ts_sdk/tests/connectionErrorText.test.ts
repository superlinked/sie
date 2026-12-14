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
import { PoolError, RequestError, SIEConnectionError } from "../src/errors.js";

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

  it("strips control characters from a server detail echoed in a pool error", async () => {
    mockFetch.mockResolvedValue(
      new Response(JSON.stringify({ detail: { message: "pool 'p\nwest' is invalid\u2028" } }), {
        status: 400,
      }),
    );
    const client = new SIEClient("http://localhost:8080");

    const error = await client.createPool("p", { l4: 1 }).catch((caught: unknown) => caught);

    expect((error as PoolError).message).toBe("Failed to create pool 'p': pool 'pwest' is invalid");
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

  it("strips control characters from a pool name in its error", async () => {
    mockFetch.mockRejectedValue(new Error("socket closed"));
    const client = new SIEClient("http://localhost:8080");

    const error = await client
      .createPool("p\r\n\u0085\u2028forged", { l4: 1 })
      .catch((caught: unknown) => caught);

    expect((error as PoolError).message).toBe("Failed to create pool 'pforged' (Error)");
  });

  it("strips control characters from the server version in its warning", async () => {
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
    expect(lines.some((line) => line.includes("server 99.0.0[2J."))).toBe(true);
    for (const line of lines) {
      expect(line).not.toContain("\u001b");
      expect(line).not.toContain("\u0085");
    }
  });

  it("strips control characters from a job id in its warnings", async () => {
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
    expect(lines.some((line) => line.includes("job job-1[2J chunk (seq=0)"))).toBe(true);
    expect(lines.some((line) => line.includes("job job-1[2J results are incomplete"))).toBe(true);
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
 * Calls whose result is only a URL origin, whatever they are given. `safeLabel`
 * is not one: it removes control characters but keeps printable userinfo, a
 * query or an error's text.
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

function declarationIn(scope: ts.Node, name: string): ts.Node | undefined {
  const variable = (list: ts.VariableDeclarationList | undefined) =>
    list?.declarations.find((decl) => ts.isIdentifier(decl.name) && decl.name.text === name);
  if (ts.isCatchClause(scope)) {
    const decl = scope.variableDeclaration;
    if (decl && ts.isIdentifier(decl.name) && decl.name.text === name) return decl;
  }
  if (ts.isFunctionLike(scope)) {
    const param = scope.parameters.find((p) => ts.isIdentifier(p.name) && p.name.text === name);
    if (param) return param;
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
      if (decl.initializer) return isErrorValue(decl.initializer, depth + 1);
      return ERROR_NAMES.has(name) && isUntyped(decl.type);
    }
    return false;
  }
  return ERROR_NAMES.has(name);
}

/** The initializer of the variable `node` names, resolved through the enclosing scopes. */
function initializerOf(node: ts.Identifier): ts.Expression | undefined {
  for (let scope: ts.Node | undefined = node.parent; scope; scope = scope.parent) {
    const decl = declarationIn(scope, node.text);
    if (decl) return ts.isVariableDeclaration(decl) ? decl.initializer : undefined;
  }
  return undefined;
}

/**
 * Whether `node` evaluates to text that holds a raw URL, through a template, a
 * concatenation, a call on it or a variable assigned from one.
 */
function carriesUrl(node: ts.Expression, depth = 0): boolean {
  const expr = unwrap(node);
  if (depth > 8) return false;
  if (isUrlName(expr)) return true;
  if (ts.isIdentifier(expr)) {
    const initializer = initializerOf(expr);
    return initializer !== undefined && carriesUrl(initializer, depth + 1);
  }
  if (ts.isTemplateExpression(expr)) {
    return expr.templateSpans.some((span) => carriesUrl(span.expression, depth + 1));
  }
  if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.PlusToken) {
    return carriesUrl(expr.left, depth + 1) || carriesUrl(expr.right, depth + 1);
  }
  if (ts.isConditionalExpression(expr)) {
    return carriesUrl(expr.whenTrue, depth + 1) || carriesUrl(expr.whenFalse, depth + 1);
  }
  if (ts.isPropertyAccessExpression(expr)) return carriesUrl(expr.expression, depth + 1);
  if (ts.isCallExpression(expr)) {
    if (ts.isIdentifier(expr.expression) && ORIGIN_FORMATTERS.has(expr.expression.text))
      return false;
    return (
      carriesUrl(expr.expression, depth + 1) ||
      expr.arguments.some((arg) => carriesUrl(arg, depth + 1))
    );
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
    const initializer = initializerOf(expr);
    return initializer !== undefined && carriesErrorText(initializer, depth + 1);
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
    // A method call on a value, such as `detail.trim()`, keeps its text. An
    // error passed to any other function is not assumed to come back as text.
    return carriesErrorText(expr.expression, depth + 1);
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
    if (expr !== unwrap(sink) && (ts.isTemplateExpression(expr) || isStringConcatenation(expr)))
      return;
    if (
      ts.isCallExpression(expr) &&
      ts.isIdentifier(expr.expression) &&
      ORIGIN_FORMATTERS.has(expr.expression.text)
    ) {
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
  ])("flags a planted %s", (_label, planted, rule) => {
    expect(leaks(planted)).toContain(rule);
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
    ].join("\n");
    expect(leaks(clean)).toEqual([]);
  });
});
