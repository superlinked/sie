/**
 * Retries of `jobs.submit` and `batches.create`.
 *
 * A submit starts new work each time the server accepts it. The clock is fake,
 * and the shared `packages/wire-fixtures/retry_classification.json` table says
 * which responses are retried; the Python SDK tests against the same table.
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SIEClient } from "../src/client.js";
import { SIEConnectionError, SIEError, ServerError } from "../src/errors.js";

const mockFetch = vi.fn();
vi.stubGlobal("fetch", mockFetch);

interface ResponseCase {
  name: string;
  status: number;
  headers: Record<string, string>;
  body: unknown;
  submit: "retry" | "terminal";
}

const cases = (
  JSON.parse(
    readFileSync(
      fileURLToPath(new URL("../../wire-fixtures/retry_classification.json", import.meta.url)),
      "utf8",
    ),
  ) as { responses: ResponseCase[] }
).responses;

function reply(status: number, body: unknown, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

const accepted = () => reply(201, { id: "work-1" });
const busy = (retryAfter: string) =>
  reply(
    503,
    { detail: { code: "QUEUE_UNAVAILABLE", message: "the queue is busy" } },
    { "Retry-After": retryAfter },
  );

const submits: Record<string, (client: SIEClient) => Promise<unknown>> = {
  "jobs.submit": (client) => client.jobs.submit({ source: ["a"], model: "m" }),
  "batches.create": (client) => client.batches.create({ input_file_id: "file-1" }),
};

type Outcome = { value: unknown } | { error: unknown };

function outcomeOf(promise: Promise<unknown>): Promise<Outcome> {
  return promise.then(
    (value) => ({ value }),
    (error: unknown) => ({ error }),
  );
}

describe.each(Object.entries(submits))("%s", (_name, submit) => {
  beforeEach(() => {
    mockFetch.mockReset();
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it.each(cases.map((testCase) => [testCase.name, testCase.submit, testCase] as const))(
    "%s is %s",
    async (_case, decision, testCase) => {
      mockFetch
        .mockResolvedValueOnce(reply(testCase.status, testCase.body, testCase.headers))
        .mockImplementation(async () => accepted());
      const outcome = outcomeOf(submit(new SIEClient("http://gw")));
      await vi.advanceTimersByTimeAsync(600_000);

      if (decision === "retry") {
        expect(await outcome).toEqual({ value: { id: "work-1" } });
        expect(mockFetch).toHaveBeenCalledTimes(2);
      } else {
        expect(await outcome).toEqual({ error: expect.any(SIEError) });
        expect(mockFetch).toHaveBeenCalledTimes(1);
      }
    },
  );

  it("waits Retry-After each time and sends the same request", async () => {
    mockFetch
      .mockResolvedValueOnce(busy("7"))
      .mockResolvedValueOnce(busy("2.5"))
      .mockImplementation(async () => accepted());
    const outcome = outcomeOf(submit(new SIEClient("http://gw")));

    await vi.advanceTimersByTimeAsync(6_999);
    expect(mockFetch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(mockFetch).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(2_499);
    expect(mockFetch).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(1);

    expect(await outcome).toEqual({ value: { id: "work-1" } });
    await vi.advanceTimersByTimeAsync(600_000);
    expect(mockFetch).toHaveBeenCalledTimes(3);
    const bodies = mockFetch.mock.calls.map(([, init]) => (init as RequestInit).body);
    expect(typeof bodies[0]).toBe("string");
    expect(new Set(bodies).size).toBe(1);
  });

  it.each([
    // The next wait would end at 150 s, the end of the default timeout.
    ["the default timeout", {}, 3],
    ["the 120 s floor", { timeoutMs: 1_000 }, 3],
    ["a longer timeout", { timeoutMs: 180_000 }, 4],
    ["a shorter provisionTimeout", { provisionTimeout: 60_000 }, 2],
    ["no provisionTimeout", { provisionTimeout: 0 }, 1],
  ])("stops at %s and throws the refusal", async (_label, options, requests) => {
    mockFetch.mockImplementation(async () => busy("50"));
    const outcome = outcomeOf(submit(new SIEClient("http://gw", options)));
    await vi.advanceTimersByTimeAsync(600_000);

    const { error } = (await outcome) as { error: ServerError };
    expect(error).toBeInstanceOf(ServerError);
    expect(error).toMatchObject({ code: "QUEUE_UNAVAILABLE", statusCode: 503 });
    expect(error.message).toContain("the queue is busy");
    expect(mockFetch).toHaveBeenCalledTimes(requests);
  });

  it("sends nothing more when a wait ends too late", async () => {
    mockFetch.mockResolvedValueOnce(busy("5")).mockImplementation(async () => accepted());
    const outcome = outcomeOf(submit(new SIEClient("http://gw")));
    await vi.advanceTimersByTimeAsync(1);
    // The clock moves on without the timer, as when the computer sleeps.
    vi.setSystemTime(Date.now() + 200_000);
    await vi.advanceTimersByTimeAsync(5_000);

    expect(await outcome).toMatchObject({ error: { code: "QUEUE_UNAVAILABLE", statusCode: 503 } });
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });

  const busyBody = { detail: { code: "QUEUE_UNAVAILABLE", message: "busy" } };
  it.each([
    ["503 without a code", () => reply(503, { detail: { message: "x" } }, { "Retry-After": "1" })],
    ["503 without Retry-After", () => reply(503, busyBody)],
    ["500", () => reply(500, busyBody, { "Retry-After": "1" })],
    ["429", () => reply(429, busyBody, { "Retry-After": "1" })],
  ])("sends a %s once", async (_label, response) => {
    mockFetch.mockResolvedValueOnce(response()).mockImplementation(async () => accepted());
    const outcome = outcomeOf(submit(new SIEClient("http://gw")));
    await vi.advanceTimersByTimeAsync(600_000);

    expect(await outcome).toEqual({ error: expect.any(SIEError) });
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });

  it("sends a dropped connection once", async () => {
    mockFetch
      .mockRejectedValueOnce(new TypeError("fetch failed"))
      .mockImplementation(async () => accepted());
    const outcome = outcomeOf(submit(new SIEClient("http://gw")));
    await vi.advanceTimersByTimeAsync(600_000);

    expect(await outcome).toEqual({ error: expect.any(SIEConnectionError) });
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });

  it("gives a retried request its whole timeout and does not retry when it times out", async () => {
    let abortedAt: number | undefined;
    const start = Date.now();
    mockFetch.mockResolvedValueOnce(busy("100")).mockImplementation(
      (_url: string, init: RequestInit) =>
        new Promise((_resolve, reject) => {
          init.signal?.addEventListener("abort", () => {
            abortedAt = Date.now() - start;
            reject(new DOMException("aborted", "AbortError"));
          });
        }),
    );
    const outcome = outcomeOf(submit(new SIEClient("http://gw", { timeoutMs: 150_000 })));
    await vi.advanceTimersByTimeAsync(600_000);

    expect(await outcome).toMatchObject({ error: { kind: "timeout" } });
    expect(abortedAt).toBe(250_000);
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });
});

describe("around the submits", () => {
  beforeEach(() => {
    mockFetch.mockReset();
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("keeps the items a job was submitted with", async () => {
    mockFetch.mockResolvedValueOnce(busy("5")).mockImplementation(async () => accepted());
    const item = { text: "before" };
    const outcome = outcomeOf(
      new SIEClient("http://gw").jobs.submit({ source: [item], model: "m" }),
    );
    await vi.advanceTimersByTimeAsync(1);
    item.text = "after";
    await vi.advanceTimersByTimeAsync(5_000);

    expect(await outcome).toEqual({ value: { id: "work-1" } });
    for (const [, init] of mockFetch.mock.calls) {
      expect(JSON.parse((init as { body: string }).body).items).toEqual([{ text: "before" }]);
    }
  });

  it.each<[string, (client: SIEClient) => Promise<unknown>]>([
    ["jobs.get", (client) => client.jobs.get("job-1")],
    ["jobs.list", (client) => client.jobs.list()],
    ["jobs.cancel", (client) => client.jobs.cancel("job-1")],
    ["batches.retrieve", (client) => client.batches.retrieve("batch-1")],
    ["batches.cancel", (client) => client.batches.cancel("batch-1")],
    ["files.upload", (client) => client.files.upload(new Uint8Array([1]), { purpose: "batch" })],
    ["files.delete", (client) => client.files.delete("file-1")],
  ])("%s is sent once", async (_name, call) => {
    mockFetch.mockImplementation(async () => busy("5"));
    const outcome = outcomeOf(call(new SIEClient("http://gw")));
    await vi.advanceTimersByTimeAsync(600_000);

    expect(await outcome).toEqual({ error: expect.any(ServerError) });
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });
});
