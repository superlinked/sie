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

  it("shows a rejected baseUrl without its userinfo", () => {
    expect(() => new SIEClient("ftp://u:p@gateway.test/")).toThrow(
      'Invalid baseUrl "ftp://***@gateway.test/"',
    );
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

const ERROR_NAMES = "(?:error|err|e|cause|lastError)";
const URL_NAMES = "(?:url|ref|wsUrl|location|baseUrl|this\\.baseUrl)";

const RULES: ReadonlyArray<readonly [string, RegExp]> = [
  ["error message", /\$\{[^}]*\.message\b[^}]*\}/],
  ["error text", new RegExp(`\\$\\{[^}]*\\bString\\(${ERROR_NAMES}\\)[^}]*\\}`)],
  ["error text", new RegExp(`\\$\\{\\s*${ERROR_NAMES}\\s*\\}`)],
  // A URL may open a template that builds a request URL, never inside text.
  ["raw URL", new RegExp(`[^\`]\\$\\{\\s*(?:JSON\\.stringify\\()?${URL_NAMES}\\)?\\s*\\}`)],
  ["console argument", new RegExp(`console\\.\\w+\\([^;]*,\\s*${ERROR_NAMES}\\s*[,)]`)],
];

/** Source text without comments, so documentation examples are not matched. */
function code(source: string): string {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, (comment) => comment.replace(/[^\n]/g, " "))
    .split("\n")
    .map((line) => line.replace(/^\s*\/\/.*$/, ""))
    .join("\n");
}

function leaks(source: string): string[] {
  const text = code(source);
  return RULES.filter(([, pattern]) => pattern.test(text)).map(([rule]) => rule);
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
    ["String()", "throw new X(`failed: ${String(error)}`);", "error text"],
    ["bare error", "throw new X(`failed: ${err}`);", "error text"],
    ["ref", "throw new RequestError(`cannot read ${JSON.stringify(ref)}`);", "raw URL"],
    ["url", 'throw new TypeError(`Invalid baseUrl "${url}"`);', "raw URL"],
    ["base URL", "console.warn(`connecting to ${this.baseUrl}`);", "raw URL"],
    ["console argument", 'console.warn("request failed", error);', "console argument"],
  ])("flags a planted %s", (_label, planted, rule) => {
    expect(leaks(planted)).toContain(rule);
  });

  it("accepts the error name, codes and a request URL", () => {
    const clean = [
      "const url = `${this.baseUrl}${path}`;",
      "throw new SIEConnectionError(`Connection failed (${error.name})`);",
      'const detail = `${error.name} (${codes.join(", ")})`;',
      "// a comment may say ${error.message}",
      "console.warn(`[SIE SDK] Connection to ${urlOriginForLogging(this.baseUrl)} failed (${err.name})`);",
    ].join("\n");
    expect(leaks(clean)).toEqual([]);
  });
});
