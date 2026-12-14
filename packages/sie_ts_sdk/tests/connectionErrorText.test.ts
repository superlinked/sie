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

  it.each([
    ["ftp://u:p@gateway.test/", 'Invalid baseUrl "ftp://gateway.test":'],
    ["htps://gateway.test/v1?token=fake-token-value", 'Invalid baseUrl "htps://gateway.test":'],
    ["ftp://gateway.test:2121/\u001b[2J", 'Invalid baseUrl "ftp://gateway.test:2121":'],
    ["admin:fake-secret@localhost:8080", "Invalid baseUrl without a host:"],
    ["u:p@gateway.test/?token=fake-token-value", "Invalid baseUrl without a host:"],
  ])("shows only the scheme, host and port of a rejected baseUrl %s", (baseUrl, shown) => {
    let message = "";
    try {
      new SIEClient(baseUrl);
    } catch (caught) {
      message = (caught as TypeError).message;
    }
    expect(message.startsWith(shown)).toBe(true);
    for (const secret of ["u:p", "admin", "fake-secret", "token", "\u001b"]) {
      expect(message).not.toContain(secret);
    }
  });

  it("strips control characters from a pool name in its error", async () => {
    mockFetch.mockRejectedValue(new Error("socket closed"));
    const client = new SIEClient("http://localhost:8080");

    const error = await client
      .createPool("p\r\nforged", { l4: 1 })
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
            "X-SIE-Server-Version": "99.0.0\u001b[2J",
          },
        },
      ),
    );
    const client = new SIEClient("http://localhost:8080");

    await client.chatCompletions({ model: "m", messages: [{ role: "user", content: "hi" }] });

    const lines = warn.mock.calls.map(([line]) => String(line));
    expect(lines.some((line) => line.includes("server 99.0.0[2J."))).toBe(true);
    for (const line of lines) expect(line).not.toContain("\u001b");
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

    await client.jobs.results("job-1\u001b[2J");

    const lines = warn.mock.calls.map(([line]) => String(line));
    expect(lines.some((line) => line.includes("job job-1[2J chunk (seq=0)"))).toBe(true);
    expect(lines.some((line) => line.includes("job job-1[2J results are incomplete"))).toBe(true);
    for (const line of lines) expect(line).not.toContain("\u001b");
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
