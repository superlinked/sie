/**
 * Retry classification, timeouts and partial batches through the real client.
 *
 * `fetch` is the stubbed transport: each case replays the shared
 * `packages/wire-fixtures/retry_classification.json` response followed by a
 * success, so every decision runs through the production retry loops. The
 * Python SDK asserts the same table in `test_retry_classification.py`.
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SIEClient } from "../src/client.js";
import {
  IncompleteBatchError,
  LoraLoadingError,
  ModelLoadingError,
  ProvisioningError,
  RateLimitError,
  ResourceExhaustedError,
  SIEConnectionError,
  SIEError,
  ServerError,
} from "../src/errors.js";
import { getRetryAfter } from "../src/internal/retry.js";
import { packMessage } from "../src/msgpack.js";

const mockFetch = vi.fn();
vi.stubGlobal("fetch", mockFetch);

interface ResponseCase {
  name: string;
  status: number;
  headers: Record<string, string>;
  body: unknown;
  idempotent: "retry" | "terminal";
  generation: "retry" | "terminal";
}

interface RetryAfterCase {
  header: string;
  seconds: number | null | "future";
}

const fixture = JSON.parse(
  readFileSync(
    fileURLToPath(new URL("../../wire-fixtures/retry_classification.json", import.meta.url)),
    "utf8",
  ),
) as { responses: ResponseCase[]; retry_after: RetryAfterCase[] };

type Operation = "encode" | "generate" | "chatCompletions";
const OPERATIONS: Operation[] = ["encode", "generate", "chatCompletions"];

function successFor(operation: Operation): Response {
  if (operation === "encode") {
    return new Response(
      packMessage({ model: "m", items: [{ id: "a", dense: { values: new Float32Array([0.5]) } }] }),
      { status: 200, headers: { "Content-Type": "application/msgpack" } },
    );
  }
  const body =
    operation === "generate"
      ? { model: "m", text: "ok", finish_reason: "stop" }
      : { id: "chat-1", object: "chat.completion", model: "m", choices: [] };
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

function fixtureResponse(testCase: ResponseCase): Response {
  return new Response(JSON.stringify(testCase.body), {
    status: testCase.status,
    headers: { "Content-Type": "application/json", ...testCase.headers },
  });
}

function call(
  client: SIEClient,
  operation: Operation,
  options: { timeoutMs?: number } = {},
): Promise<unknown> {
  if (operation === "encode") {
    return client.encode("m", { id: "a", text: "hi" });
  }
  if (operation === "generate") {
    return client.generate("m", "hi", { maxNewTokens: 4, ...options });
  }
  return client.chatCompletions(
    { model: "m", messages: [{ role: "user", content: "hi" }] },
    options,
  );
}

async function settle(promise: Promise<unknown>, advanceMs: number) {
  const outcome = promise.then(
    (value) => ({ ok: true as const, value }),
    (error: unknown) => ({ ok: false as const, error }),
  );
  await vi.advanceTimersByTimeAsync(advanceMs);
  return outcome;
}

function fetchFailure(cause: unknown): TypeError {
  return new TypeError("fetch failed", { cause });
}

function codedError(code: string): Error {
  return Object.assign(new Error(code), { code });
}

describe("shared retry classification table", () => {
  beforeEach(() => {
    mockFetch.mockReset();
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  for (const operation of OPERATIONS) {
    const operationClass = operation === "encode" ? "idempotent" : "generation";
    for (const testCase of fixture.responses) {
      it(`${operation}: ${testCase.name} is ${testCase[operationClass]}`, async () => {
        mockFetch
          .mockResolvedValueOnce(fixtureResponse(testCase))
          .mockResolvedValueOnce(successFor(operation));
        const client = new SIEClient("http://localhost:8080");

        const outcome = await settle(call(client, operation), 10_000);

        if (testCase[operationClass] === "retry") {
          expect(outcome.ok).toBe(true);
          expect(mockFetch).toHaveBeenCalledTimes(2);
        } else {
          expect(outcome.ok).toBe(false);
          expect(outcome.ok ? undefined : outcome.error).toBeInstanceOf(SIEError);
          expect(mockFetch).toHaveBeenCalledTimes(1);
        }
      });
    }
  }

  for (const testCase of fixture.retry_after) {
    it(`parses Retry-After ${JSON.stringify(testCase.header)}`, () => {
      vi.useRealTimers();
      const parsed = getRetryAfter(testCase.header);
      if (testCase.seconds === "future") {
        expect(parsed).toBeGreaterThan(0);
      } else if (testCase.seconds === null) {
        expect(parsed).toBeUndefined();
      } else {
        expect(parsed).toBe(testCase.seconds * 1000);
      }
    });
  }

  const LORA_LOADING: ResponseCase = {
    name: "lora_loading",
    status: 503,
    headers: { "Retry-After": "1" },
    body: { detail: { code: "LORA_LOADING", message: "The selected LoRA is loading" } },
    idempotent: "retry",
    generation: "terminal",
  };

  const NOT_RETRIED = {
    provisioning: ProvisioningError,
    model_loading: ModelLoadingError,
    resource_exhausted: ResourceExhaustedError,
    queue_full: ServerError,
    rate_limit: RateLimitError,
    gateway_timeout: ServerError,
    lora_loading: LoraLoadingError,
  };
  for (const operation of OPERATIONS) {
    for (const [name, errorClass] of Object.entries(NOT_RETRIED)) {
      // The generation calls never retry a loading LoRA.
      if (name === "lora_loading" && operation !== "encode") continue;
      it(`${operation}: ${name} that must not be retried throws its typed error at once`, async () => {
        const testCase = [...fixture.responses, LORA_LOADING].find((entry) => entry.name === name);
        if (testCase === undefined) throw new Error(`no case ${name}`);
        mockFetch
          .mockResolvedValueOnce(
            fixtureResponse({
              ...testCase,
              headers: { ...testCase.headers, "X-Should-Retry": "False" },
            }),
          )
          .mockResolvedValueOnce(successFor(operation));
        const outcome = await settle(call(new SIEClient("http://localhost:8080"), operation), 0);
        expect(outcome.ok ? undefined : outcome.error).toBeInstanceOf(errorClass);
        expect(mockFetch).toHaveBeenCalledTimes(1);
      });
    }
  }

  const withHint = (testCase: ResponseCase, hint: string): Response =>
    fixtureResponse({ ...testCase, headers: { ...testCase.headers, "Retry-After": hint } });

  for (const hint of ["0", "0.001", "Wed, 21 Oct 2015 07:28:00 GMT"]) {
    for (const operation of OPERATIONS) {
      const operationClass = operation === "encode" ? "idempotent" : "generation";
      for (const testCase of [...fixture.responses, LORA_LOADING]) {
        if (testCase[operationClass] !== "retry" || !testCase.headers["Retry-After"]) continue;
        it(`${operation}: ${testCase.name} with Retry-After ${hint} waits a short time`, async () => {
          mockFetch
            .mockResolvedValueOnce(withHint(testCase, hint))
            .mockResolvedValueOnce(successFor(operation));
          const answered = call(new SIEClient("http://localhost:8080"), operation);
          await vi.advanceTimersByTimeAsync(74);
          expect(mockFetch).toHaveBeenCalledTimes(1);
          await vi.advanceTimersByTimeAsync(27);
          await answered;
          expect(mockFetch).toHaveBeenCalledTimes(2);
        });
      }
    }

    it(`jobs.submit: a refusal with Retry-After ${hint} waits a short time`, async () => {
      const refused = fixture.responses.find(
        ({ name }) => name === "queue_unavailable_backpressure",
      );
      if (refused === undefined) throw new Error("the fixture has no queue backpressure case");
      mockFetch.mockResolvedValueOnce(withHint(refused, hint)).mockResolvedValueOnce(
        new Response(JSON.stringify({ id: "job-1", status: "queued" }), {
          status: 202,
          headers: { "Content-Type": "application/json" },
        }),
      );
      const submitted = new SIEClient("http://localhost:8080").jobs.submit({
        source: ["a"],
        model: "m",
      });
      await vi.advanceTimersByTimeAsync(74);
      expect(mockFetch).toHaveBeenCalledTimes(1);
      await vi.advanceTimersByTimeAsync(27);
      await submitted;
      expect(mockFetch).toHaveBeenCalledTimes(2);
    });
  }

  it("the error keeps the Retry-After the server sent", async () => {
    const limited = fixture.responses.find(({ name }) => name === "rate_limit");
    if (limited === undefined) throw new Error("the fixture has no rate limit case");
    mockFetch.mockImplementation(async () => withHint(limited, "0"));
    const client = new SIEClient("http://localhost:8080", { provisionTimeout: 50 });
    const outcome = await settle(call(client, "encode"), 200);
    expect(mockFetch).toHaveBeenCalledTimes(1);
    expect(outcome).toMatchObject({
      ok: false,
      error: { name: "RateLimitError", retryAfter: 0 },
    });
  });

  it("retries queue backpressure before a stream opens", async () => {
    const backpressure = fixture.responses.find(
      (testCase) => testCase.name === "openai_transport_failure_backpressure",
    );
    if (!backpressure) throw new Error("fixture case missing");
    mockFetch.mockResolvedValueOnce(fixtureResponse(backpressure)).mockResolvedValueOnce(
      new Response('data: {"request_id":"r","seq":0,"text_delta":"ok","done":true}\n\n', {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );
    const client = new SIEClient("http://localhost:8080");

    const chunks: unknown[] = [];
    const consumed = (async () => {
      for await (const chunk of client.streamGenerate("m", "hi", { maxNewTokens: 4 })) {
        chunks.push(chunk);
      }
    })();
    await vi.advanceTimersByTimeAsync(10_000);
    await consumed;

    expect(mockFetch).toHaveBeenCalledTimes(2);
    expect(chunks).toHaveLength(1);
  });
});

describe("a just-created API key", () => {
  const apiKey = "sk-sie-just-created";
  const keyState = fixture.responses.find((testCase) => testCase.name === "key_state_unavailable");
  if (!keyState) throw new Error("fixture case missing");
  const retryAfterMs = Number(keyState.headers["Retry-After"]) * 1000;
  const operations = [...OPERATIONS, "streamGenerate"] as const;

  function successOf(operation: (typeof operations)[number]): Response {
    if (operation !== "streamGenerate") return successFor(operation);
    return new Response('data: {"request_id":"r","seq":0,"text_delta":"ok","done":true}\n\n', {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    });
  }

  async function run(client: SIEClient, operation: (typeof operations)[number]): Promise<unknown> {
    if (operation !== "streamGenerate") return call(client, operation);
    const chunks: unknown[] = [];
    for await (const chunk of client.streamGenerate("m", "hi", { maxNewTokens: 4 })) {
      chunks.push(chunk);
    }
    return chunks;
  }

  beforeEach(() => {
    mockFetch.mockReset();
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  for (const operation of operations) {
    it(`${operation}: the first request waits out KEY_STATE_UNAVAILABLE and is retried`, async () => {
      mockFetch
        .mockResolvedValueOnce(fixtureResponse(keyState))
        .mockResolvedValueOnce(successOf(operation));
      const client = new SIEClient("http://localhost:8080", { apiKey, provisionTimeout: 30_000 });

      const outcome = run(client, operation).then(
        () => ({ ok: true as const }),
        (error: unknown) => ({ ok: false as const, error }),
      );
      await vi.advanceTimersByTimeAsync(retryAfterMs - 1);
      expect(mockFetch).toHaveBeenCalledTimes(1);
      await vi.advanceTimersByTimeAsync(1);

      expect(await outcome).toEqual({ ok: true });
      expect(mockFetch).toHaveBeenCalledTimes(2);
      for (const [, init] of mockFetch.mock.calls) {
        expect(new Headers((init as RequestInit).headers).get("Authorization")).toBe(
          `Bearer ${apiKey}`,
        );
      }
    });

    it(`${operation}: KEY_STATE_UNAVAILABLE is thrown when its wait would end the budget`, async () => {
      mockFetch
        .mockResolvedValueOnce(fixtureResponse(keyState))
        .mockResolvedValueOnce(successOf(operation));
      const client = new SIEClient("http://localhost:8080", {
        apiKey,
        provisionTimeout: retryAfterMs,
      });

      const outcome = await settle(run(client, operation), 0);

      expect(outcome.ok).toBe(false);
      const error = outcome.ok ? undefined : outcome.error;
      expect(error).toBeInstanceOf(ServerError);
      expect((error as ServerError).code).toBe("KEY_STATE_UNAVAILABLE");
      expect((error as ServerError).statusCode).toBe(503);
      expect(mockFetch).toHaveBeenCalledTimes(1);
    });
  }
});

describe("a reached upstream rate cap", () => {
  const rateCap = fixture.responses.find((testCase) => testCase.name === "upstream_rate_cap");
  if (!rateCap) throw new Error("fixture case missing");
  const retryAfterMs = Number(rateCap.headers["Retry-After"]) * 1000;

  beforeEach(() => {
    mockFetch.mockReset();
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  for (const operation of ["generate", "chatCompletions"] as const) {
    it(`${operation}: the 429 is retried after its Retry-After`, async () => {
      mockFetch
        .mockResolvedValueOnce(fixtureResponse(rateCap))
        .mockResolvedValueOnce(successFor(operation));
      const client = new SIEClient("http://localhost:8080", { provisionTimeout: 30_000 });

      const outcome = call(client, operation).then(
        () => ({ ok: true as const }),
        (error: unknown) => ({ ok: false as const, error }),
      );
      await vi.advanceTimersByTimeAsync(retryAfterMs - 1);
      expect(mockFetch).toHaveBeenCalledTimes(1);
      await vi.advanceTimersByTimeAsync(1);

      expect(await outcome).toEqual({ ok: true });
      expect(mockFetch).toHaveBeenCalledTimes(2);
    });
  }
});

describe("fetch failure classification", () => {
  beforeEach(() => {
    mockFetch.mockReset();
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it.each([
    ["DNS name not found", codedError("ENOTFOUND")],
    ["expired certificate", codedError("CERT_HAS_EXPIRED")],
    ["untrusted certificate", codedError("UNABLE_TO_VERIFY_LEAF_SIGNATURE")],
    ["TLS protocol mismatch", codedError("ERR_SSL_WRONG_VERSION_NUMBER")],
  ])("does not retry a permanent failure: %s", async (_label, cause) => {
    mockFetch
      .mockRejectedValueOnce(fetchFailure(cause))
      .mockResolvedValueOnce(successFor("encode"));
    const client = new SIEClient("https://gateway.example.test");

    const outcome = await settle(call(client, "encode"), 10_000);

    expect(outcome.ok).toBe(false);
    const error = outcome.ok ? undefined : outcome.error;
    expect(error).toBeInstanceOf(SIEConnectionError);
    expect((error as SIEConnectionError).kind).toBe("other");
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["connection refused", codedError("ECONNREFUSED")],
    ["temporary DNS failure", codedError("EAI_AGAIN")],
    ["connect timeout", codedError("UND_ERR_CONNECT_TIMEOUT")],
    [
      "every address refused",
      Object.assign(new AggregateError([codedError("ECONNREFUSED"), codedError("ENETUNREACH")]), {
        code: "ECONNREFUSED",
      }),
    ],
    ["no cause", undefined],
  ])("retries a transient connection failure: %s", async (_label, cause) => {
    mockFetch
      .mockRejectedValueOnce(fetchFailure(cause))
      .mockResolvedValueOnce(successFor("encode"));
    const client = new SIEClient("http://localhost:8080");

    const outcome = await settle(call(client, "encode"), 10_000);

    expect(outcome.ok).toBe(true);
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });

  const GENERATIONS: Record<string, (client: SIEClient) => Promise<unknown>> = {
    generate: (client) => client.generate("m", "hi", { maxNewTokens: 4 }),
    chatCompletions: (client) => client.chatCompletions({ model: "m", messages: [] }),
    responses: (client) => client.responses({ model: "m", input: "hi" }),
    streamGenerate: async (client) => {
      for await (const chunk of client.streamGenerate("m", "hi", { maxNewTokens: 4 })) return chunk;
    },
  };

  const generated = (name: string) =>
    name === "streamGenerate"
      ? new Response('data: {"seq":0,"text_delta":"ok","done":true}\n\ndata: [DONE]\n\n')
      : successFor(name === "generate" ? "generate" : "chatCompletions");

  it.each(Object.entries(GENERATIONS))(
    "%s sends a refused request again, because nothing was sent",
    async (name, generation) => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
      mockFetch
        .mockRejectedValueOnce(fetchFailure(codedError("ECONNREFUSED")))
        .mockRejectedValueOnce(fetchFailure(codedError("ECONNREFUSED")))
        .mockResolvedValueOnce(generated(name));

      const outcome = await settle(generation(new SIEClient("http://localhost:8080")), 10_000);

      expect(outcome.ok).toBe(true);
      expect(mockFetch).toHaveBeenCalledTimes(3);
      expect(warn).toHaveBeenCalledTimes(1);
      warn.mockRestore();
    },
  );

  it.each(
    Object.entries(GENERATIONS).flatMap(([name, generation]) => [
      [name, "a reset connection", codedError("ECONNRESET"), {}, generation] as const,
      [name, "a failure without a cause", undefined, {}, generation] as const,
      [
        name,
        "one unreachable address",
        new AggregateError([codedError("ECONNREFUSED"), codedError("ENETUNREACH")]),
        {},
        generation,
      ] as const,
      [
        name,
        "a refusal without waitForCapacity",
        codedError("ECONNREFUSED"),
        { waitForCapacity: false },
        generation,
      ] as const,
    ]),
  )("%s does not send again after %s", async (_name, _label, cause, options, generation) => {
    mockFetch.mockRejectedValue(fetchFailure(cause));

    const outcome = await settle(
      generation(new SIEClient("http://localhost:8080", options)),
      10_000,
    );

    expect(outcome.ok ? undefined : outcome.error).toBeInstanceOf(SIEConnectionError);
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });

  it("generate stops waiting for a refused connection at the provisioning budget", async () => {
    mockFetch.mockRejectedValue(fetchFailure(codedError("ECONNREFUSED")));
    const client = new SIEClient("http://localhost:8080", { provisionTimeout: 12_000 });
    const start = Date.now();
    let ended = 0;

    const outcome = await settle(
      call(client, "generate").finally(() => {
        ended = Date.now() - start;
      }),
      60_000,
    );

    expect(outcome.ok ? undefined : outcome.error).toMatchObject({ kind: "connect" });
    expect(ended).toBe(12_000);
  });

  it("does not retry a response timeout reported by the runtime", async () => {
    mockFetch
      .mockRejectedValueOnce(fetchFailure(codedError("UND_ERR_HEADERS_TIMEOUT")))
      .mockResolvedValueOnce(successFor("encode"));
    const client = new SIEClient("http://localhost:8080");

    const outcome = await settle(call(client, "encode"), 10_000);

    expect(outcome.ok).toBe(false);
    expect((outcome.ok ? undefined : outcome.error) as SIEConnectionError).toMatchObject({
      kind: "timeout",
    });
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });
});

describe("per-call generation timeout", () => {
  beforeEach(() => {
    mockFetch.mockReset();
    vi.useFakeTimers();
    mockFetch.mockImplementation(
      (_url: string, init: RequestInit) =>
        new Promise<Response>((_resolve, reject) => {
          init.signal?.addEventListener("abort", () =>
            reject(new DOMException("aborted", "AbortError")),
          );
        }),
    );
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it.each(["generate", "chatCompletions"] as const)(
    "%s waits for the per-call timeoutMs instead of the client default",
    async (operation) => {
      const client = new SIEClient("http://localhost:8080", { timeoutMs: 1_000 });

      const outcome = settle(call(client, operation, { timeoutMs: 5_000 }), 0);
      await vi.advanceTimersByTimeAsync(1_000);
      expect(mockFetch.mock.calls[0]?.[1]?.signal?.aborted).toBe(false);
      await vi.advanceTimersByTimeAsync(4_000);
      const settled = await outcome;

      expect(settled.ok).toBe(false);
      expect((settled.ok ? undefined : settled.error) as SIEConnectionError).toMatchObject({
        kind: "timeout",
      });
      expect(mockFetch).toHaveBeenCalledTimes(1);
    },
  );

  it("defaults to a per-attempt timeout of 180 s", async () => {
    const client = new SIEClient("http://localhost:8080");

    const outcome = settle(call(client, "generate"), 0);
    await vi.advanceTimersByTimeAsync(179_000);
    expect(mockFetch.mock.calls[0]?.[1]?.signal?.aborted).toBe(false);
    await vi.advanceTimersByTimeAsync(1_000);
    const settled = await outcome;

    expect(settled.ok).toBe(false);
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });
});

describe("partial batches", () => {
  beforeEach(() => {
    mockFetch.mockReset();
  });

  it("keeps the returned results on IncompleteBatchError", async () => {
    mockFetch.mockResolvedValueOnce(
      new Response(
        packMessage({
          model: "m",
          items: [
            {
              id: "b",
              entities: [],
              error: { code: "INPUT_TOO_LONG", message: "too long" },
            },
          ],
        }),
        {
          status: 200,
          headers: { "Content-Type": "application/msgpack", "X-SIE-Request-ID": "req-1" },
        },
      ),
    );
    const client = new SIEClient("http://localhost:8080");

    const error = await client
      .extract(
        "m",
        [
          { id: "a", text: "x" },
          { id: "b", text: "y" },
        ],
        { labels: ["person"] },
      )
      .catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(IncompleteBatchError);
    const incomplete = error as IncompleteBatchError;
    expect(incomplete.missingIds).toEqual(["a"]);
    expect(incomplete.results).toHaveLength(1);
    expect(incomplete.results[0]).toMatchObject({
      id: "b",
      error: { code: "INPUT_TOO_LONG", message: "too long" },
      request: { id: "req-1" },
    });
  });
});
