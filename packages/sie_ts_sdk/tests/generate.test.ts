/**
 * SIEClient.generate() tests.
 *
 * Verify that:
 * - The request body is JSON (not msgpack).
 * - The aggregated response envelope parses into a ``GenerateResult``.
 * - The SDK surfaces SIE-native timing metadata (ttftMs, tpotMs, attemptId).
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SIEClient } from "../src/client.js";
import {
  RequestError,
  ResourceExhaustedError,
  SIEConnectionError,
  type ServerError,
} from "../src/errors.js";
import { MINIMAL_JPEG_BASE64, MINIMAL_JPEG_BYTES } from "./fixtures.js";

const mockFetch = vi.fn();
vi.stubGlobal("fetch", mockFetch);

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("SIEClient.generate", () => {
  beforeEach(() => {
    mockFetch.mockClear();
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  it("parses the streaming envelope into a GenerateResult", async () => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({
        model: "Qwen__Qwen3-4B-Instruct-2507",
        text: "Hello world!",
        finish_reason: "stop",
        usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
        attempt_id: "att-abc",
        ttft_ms: 120.5,
        tpot_ms: 45.2,
      }),
    );

    const client = new SIEClient("http://localhost:8080");
    const result = await client.generate("Qwen__Qwen3-4B-Instruct-2507", "Hi", {
      maxNewTokens: 32,
    });

    expect(result.model).toBe("Qwen__Qwen3-4B-Instruct-2507");
    expect(result.text).toBe("Hello world!");
    expect(result.finishReason).toBe("stop");
    expect(result.usage.promptTokens).toBe(5);
    expect(result.usage.completionTokens).toBe(3);
    expect(result.usage.totalTokens).toBe(8);
    expect(result.attemptId).toBe("att-abc");
    expect(result.ttftMs).toBe(120.5);
    expect(result.tpotMs).toBe(45.2);
    const omittedSamplerBody = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(omittedSamplerBody).not.toHaveProperty("temperature");
    expect(omittedSamplerBody).not.toHaveProperty("top_p");
  });

  it("sends a JSON body with snake_case field names", async () => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({
        model: "m",
        text: "x",
        finish_reason: "stop",
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        attempt_id: "a",
      }),
    );

    const client = new SIEClient("http://localhost:8080");
    await client.generate("m", "Hi", {
      maxNewTokens: 8,
      temperature: 1.0,
      topP: 1.0,
      stop: ["</s>"],
      frequencyPenalty: 0.25,
      presencePenalty: -0.5,
      grammar: { regex: "[a-z]+", label: null, strict: null },
      seed: -1,
      logitBias: { "123": 1.5 },
      routingKey: "tenant-7",
      promptCacheKey: "prompt-9",
      safetyIdentifier: "safety-3",
      loraAdapter: "sql-adapter",
      adapterOptions: { overall_timeout_s: 30 },
    });

    expect(mockFetch).toHaveBeenCalledOnce();
    const [url, init] = mockFetch.mock.calls[0];
    expect(url).toBe("http://localhost:8080/v1/generate/m");
    expect(init.method).toBe("POST");
    expect(init.redirect).toBe("manual");
    expect(init.headers["Content-Type"]).toBe("application/json");
    expect(init.headers.Accept).toBe("application/json");
    const body = JSON.parse(init.body);
    expect(body).toEqual({
      prompt: "Hi",
      max_new_tokens: 8,
      temperature: 1.0,
      top_p: 1.0,
      stop: ["</s>"],
      frequency_penalty: 0.25,
      presence_penalty: -0.5,
      grammar: { regex: "[a-z]+", label: null, strict: null },
      seed: -1,
      logit_bias: { "123": 1.5 },
      routing_key: "tenant-7",
      prompt_cache_key: "prompt-9",
      safety_identifier: "safety-3",
      lora_adapter: "sql-adapter",
      options: { overall_timeout_s: 30 },
    });
  });

  it("serializes native images as canonical base64 JSON envelopes", async () => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({
        model: "vision-model",
        text: "caption",
        finish_reason: "stop",
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
    );

    const client = new SIEClient("http://localhost:8080");
    await client.generate("vision-model", "Describe this image", {
      maxNewTokens: 8,
      images: [MINIMAL_JPEG_BYTES],
    });

    const body = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(body.images).toEqual([{ data: MINIMAL_JPEG_BASE64, format: "jpeg" }]);
    expect(body.images[0].data).not.toBeInstanceOf(Uint8Array);
  });

  it("accepts a valid grammar held in the legacy broad record type", async () => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({
        model: "m",
        text: "123",
        finish_reason: "stop",
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
    );
    const grammar: Record<string, unknown> = { regex: "\\d+" };

    const client = new SIEClient("http://localhost:8080");
    await client.generate("m", "Return digits", { maxNewTokens: 8, grammar });

    const body = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(body.grammar).toEqual(grammar);
  });

  it.each([
    {},
    { json_schema: {}, regex: "x" },
    { regex: 123 },
    { ebnf: "root", unknown: true },
    { regex: "x", label: 123 },
    { ebnf: "root", strict: "yes" },
  ])("rejects an invalid grammar before request: %j", async (grammar) => {
    const client = new SIEClient("http://localhost:8080");
    await expect(
      client.generate("m", "Hi", {
        maxNewTokens: 8,
        grammar: grammar as never,
      }),
    ).rejects.toThrow();
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it.each([Number.MAX_SAFE_INTEGER + 1, Number.MIN_SAFE_INTEGER - 1, 1.5, Number.NaN])(
    "rejects a seed that JSON cannot preserve exactly: %s",
    async (seed) => {
      const client = new SIEClient("http://localhost:8080");
      await expect(client.generate("m", "Hi", { maxNewTokens: 8, seed })).rejects.toThrow(
        RangeError,
      );
      expect(mockFetch).not.toHaveBeenCalled();
    },
  );

  it("normalizes HF-style model ids to SIE-safe route ids", async () => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({
        model: "Qwen__Qwen3-4B-Instruct-2507",
        text: "x",
        finish_reason: "stop",
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        attempt_id: "a",
      }),
    );

    const client = new SIEClient("http://localhost:8080");
    await client.generate("Qwen/Qwen3-4B-Instruct-2507", "Hi", { maxNewTokens: 8 });

    const [url] = mockFetch.mock.calls[0];
    expect(url).toBe("http://localhost:8080/v1/generate/Qwen__Qwen3-4B-Instruct-2507");
  });

  it("throws RequestError on non-object response", async () => {
    mockFetch.mockResolvedValueOnce(
      new Response(JSON.stringify("not an object"), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const client = new SIEClient("http://localhost:8080");
    await expect(client.generate("m", "hi", { maxNewTokens: 4 })).rejects.toBeInstanceOf(
      RequestError,
    );
  });

  it("reports malformed JSON without exposing response headers or body", async () => {
    mockFetch.mockResolvedValueOnce(
      new Response("SECRET-RESPONSE-BODY", {
        status: 200,
        headers: {
          "Content-Type": "application/PRIVATE-TOKEN-ABC",
          Location: "https://redirect.example/private-token",
        },
      }),
    );

    const client = new SIEClient("http://localhost:8080");
    const error = await client
      .generate("m", "hi", { maxNewTokens: 4 })
      .catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(RequestError);
    const requestError = error as RequestError & { cause?: unknown; stack?: string };
    expect(requestError.statusCode).toBe(200);
    expect(requestError.message).toContain(
      "Malformed generate JSON response (status=200, content_type=other, body_bytes=20)",
    );
    expect(requestError.message).not.toContain("PRIVATE-TOKEN-ABC");
    expect(requestError.message).not.toContain("SECRET-RESPONSE-BODY");
    expect(requestError.message).not.toContain("private-token");
    expect(requestError.stack).not.toContain("SECRET-RESPONSE-BODY");
    expect(requestError.cause).toBeUndefined();
    expect(mockFetch).toHaveBeenCalledOnce();
  });

  // H4 regression: a truncated / malformed envelope must NOT silently
  // produce an empty completion. Missing or non-string `model` / `text`
  // raises (matches the Python SDK contract).
  it("throws RequestError when the envelope is missing model", async () => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({
        text: "hello",
        finish_reason: "stop",
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
    );

    const client = new SIEClient("http://localhost:8080");
    await expect(client.generate("m", "hi", { maxNewTokens: 4 })).rejects.toThrow(
      /missing string 'model'/,
    );
  });

  it("throws RequestError when the envelope is missing text", async () => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({
        model: "m",
        finish_reason: "stop",
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
    );

    const client = new SIEClient("http://localhost:8080");
    await expect(client.generate("m", "hi", { maxNewTokens: 4 })).rejects.toThrow(
      /missing string 'text'/,
    );
  });

  it("throws RequestError when model/text are present but not strings", async () => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({
        model: "m",
        text: 123,
        finish_reason: "stop",
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
    );

    const client = new SIEClient("http://localhost:8080");
    await expect(client.generate("m", "hi", { maxNewTokens: 4 })).rejects.toBeInstanceOf(
      RequestError,
    );
  });

  it("forwards gpu and pool routing headers", async () => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({
        model: "m",
        text: "x",
        finish_reason: "stop",
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        attempt_id: "a",
      }),
    );

    const client = new SIEClient("http://localhost:8080");
    await client.generate("m", "hi", { maxNewTokens: 8, gpu: "eval-bench/l4" });

    const [, init] = mockFetch.mock.calls[0];
    expect(init.headers["X-SIE-Pool"]).toBe("eval-bench");
    expect(init.headers["X-SIE-MACHINE-PROFILE"]).toBe("l4");
  });
});

/**
 * B1c regression: generate() is non-idempotent (no dedup key), so a
 * `fetch` `TypeError` — which can be raised for a connection dropped
 * AFTER the request body was sent (mid-flight) — must NOT be retried.
 * Retrying would issue a SECOND billable generation. The safe
 * pre-execution capacity signals (503 PROVISIONING, 503 MODEL_LOADING)
 * are detected from the HTTP status and ARE still retried.
 */
describe("SIEClient.generate retry semantics (B1c)", () => {
  beforeEach(() => {
    mockFetch.mockClear();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.clearAllMocks();
  });

  it("does NOT retry a mid-flight TypeError even when waitForCapacity is true", async () => {
    const client = new SIEClient("http://localhost:8080", {
      timeout: 30_000,
      provisionTimeout: 60_000,
    });

    // `fetch` throws TypeError for any network failure; a second attempt
    // could double-bill, so generate() must surface it without retrying.
    mockFetch.mockRejectedValue(new TypeError("fetch failed"));

    await expect(
      client.generate("m", "hi", { maxNewTokens: 8, waitForCapacity: true }),
    ).rejects.toBeInstanceOf(SIEConnectionError);

    // Crucially: exactly ONE call, no retry.
    expect(mockFetch).toHaveBeenCalledOnce();
  });

  it.each([
    "https://redirect.example/private-token?__modal_attempt_token=opaque",
    "https://gateway.example.test.attacker.example/result?__modal_attempt_token=opaque",
    "http://gateway.example.test/result?__modal_attempt_token=opaque",
    "https://user@gateway.example.test/result?__modal_attempt_token=opaque",
    "/result",
    "/result?__modal_attempt_token=one&__modal_attempt_token=two",
    "/result?__modal_attempt_token=opaque#fragment",
  ])("refuses an unsafe continuation without following or reposting: %s", async (location) => {
    const client = new SIEClient("https://gateway.example.test", {
      timeout: 30_000,
      provisionTimeout: 60_000,
    });
    mockFetch.mockResolvedValueOnce(
      new Response(null, {
        status: 303,
        headers: { Location: location },
      }),
    );

    await expect(
      client.generate("m", "hi", { maxNewTokens: 8, waitForCapacity: true }),
    ).rejects.toMatchObject({
      name: "RequestError",
      statusCode: 303,
      message: "Unexpected HTTP redirect (status=303)",
    });

    expect(mockFetch).toHaveBeenCalledOnce();
    expect(mockFetch.mock.calls[0]?.[1].redirect).toBe("manual");
  });

  it("consumes a same-origin Modal continuation by GET without reposting", async () => {
    mockFetch
      .mockResolvedValueOnce(
        new Response(null, {
          status: 303,
          headers: { Location: "/v1/generate/m?__modal_attempt_token=opaque" },
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          model: "m",
          text: "ok",
          finish_reason: "stop",
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
          attempt_id: "a",
        }),
      );

    const client = new SIEClient("https://gateway.example.test", { apiKey: "secret" });
    const result = await client.generate("m", "hi", { maxNewTokens: 8 });

    expect(result.text).toBe("ok");
    expect(mockFetch).toHaveBeenCalledTimes(2);
    expect(mockFetch.mock.calls[0]?.[1].method).toBe("POST");
    expect(mockFetch.mock.calls[1]?.[0]).toBe(
      "https://gateway.example.test/v1/generate/m?__modal_attempt_token=opaque",
    );
    expect(mockFetch.mock.calls[1]?.[1].method).toBe("GET");
    expect(mockFetch.mock.calls[1]?.[1].headers.Authorization).toBe("Bearer secret");
    expect(mockFetch.mock.calls[1]?.[1].redirect).toBe("manual");
  });

  describe("a request the server answers with a continuation", () => {
    const RESULT = "https://gateway.example.test/result?__modal_attempt_token=opaque";
    const CALLS: Record<string, (client: SIEClient) => Promise<unknown>> = {
      generate: (client) => client.generate("m", "hi", { maxNewTokens: 8 }),
      chatCompletions: (client) => client.chatCompletions({ model: "m", messages: [] }),
      responses: (client) => client.responses({ model: "m", input: "hi" }),
    };

    /** Answers each fetch after `delayMs`, unless its signal fires first. */
    function answerAfter(delayMs: number, response: Response) {
      return (_url: string, init: RequestInit) =>
        new Promise<Response>((resolve, reject) => {
          const timer = setTimeout(() => resolve(response), delayMs);
          init.signal?.addEventListener("abort", () => {
            clearTimeout(timer);
            reject(Object.assign(new Error("aborted"), { name: "AbortError" }));
          });
        });
    }
    const redirect = () => new Response(null, { status: 303, headers: { Location: RESULT } });

    it.each(Object.entries(CALLS))("%s gives each hop its own timeout", async (_name, call) => {
      vi.useFakeTimers();
      mockFetch
        .mockImplementationOnce(answerAfter(800, redirect()))
        .mockImplementationOnce(answerAfter(800, redirect()))
        .mockImplementationOnce(answerAfter(800, jsonResponse({ model: "m", text: "ok" })));
      const client = new SIEClient("https://gateway.example.test", { timeoutMs: 1_000 });

      const outcome = call(client).then(
        () => "ok",
        (error: unknown) => error,
      );
      await vi.advanceTimersByTimeAsync(10_000);

      expect(await outcome).toBe("ok");
      expect(mockFetch).toHaveBeenCalledTimes(3);
    });

    it("fetches a result that is ready after the provisioning budget", async () => {
      vi.useFakeTimers();
      mockFetch
        .mockImplementationOnce(answerAfter(800, redirect()))
        .mockImplementationOnce(answerAfter(800, jsonResponse({ model: "m", text: "ok" })));
      const client = new SIEClient("https://gateway.example.test", {
        timeoutMs: 1_000,
        provisionTimeout: 100,
      });

      const outcome = client.generate("m", "hi", { maxNewTokens: 8 });
      await vi.advanceTimersByTimeAsync(10_000);

      expect((await outcome).text).toBe("ok");
    });

    it("still ends a hop that does not answer", async () => {
      vi.useFakeTimers();
      mockFetch
        .mockImplementationOnce(answerAfter(800, redirect()))
        .mockImplementationOnce(answerAfter(5_000, jsonResponse({ model: "m", text: "ok" })));
      const client = new SIEClient("https://gateway.example.test", { timeoutMs: 1_000 });

      const outcome = client
        .generate("m", "hi", { maxNewTokens: 8 })
        .catch((error: unknown) => error);
      await vi.advanceTimersByTimeAsync(10_000);

      expect(await outcome).toMatchObject({ name: "SIEConnectionError", kind: "timeout" });
    });

    it.each(
      Object.entries(CALLS).flatMap(([name, call]) =>
        [
          [503, "PROVISIONING", "ProvisioningError"],
          [503, "MODEL_LOADING", "ModelLoadingError"],
          [503, "RESOURCE_EXHAUSTED", "ResourceExhaustedError"],
          [503, "QUEUE_FULL", "ServerError"],
          [429, "RATE_LIMIT", "RateLimitError"],
        ].map(([status, code, error]) => [name, status, code, error, call] as const),
      ),
    )(
      "%s does not send the request again after a %i %s from it",
      async (_name, status, code, name, call) => {
        vi.useFakeTimers();
        mockFetch.mockImplementation(async (_url: string, init: RequestInit) =>
          init.method === "POST"
            ? redirect()
            : new Response(JSON.stringify({ error: { code, message: "busy" } }), {
                status: status as number,
                headers: { "Content-Type": "application/json", "Retry-After": "1" },
              }),
        );
        const client = new SIEClient("https://gateway.example.test");

        const outcome = call(client).catch((error: unknown) => error);
        await vi.advanceTimersByTimeAsync(30_000);

        expect(await outcome).toMatchObject({ name, retryAfter: 1_000 });
        expect(mockFetch.mock.calls.map(([, init]) => init.method)).toEqual(["POST", "GET"]);
      },
    );
  });

  it("does NOT retry a mid-flight TypeError when waitForCapacity is false", async () => {
    const client = new SIEClient("http://localhost:8080", { timeout: 1000 });

    mockFetch.mockRejectedValue(new TypeError("fetch failed"));

    await expect(
      client.generate("m", "hi", { maxNewTokens: 8, waitForCapacity: false }),
    ).rejects.toBeInstanceOf(SIEConnectionError);
    expect(mockFetch).toHaveBeenCalledOnce();
  });

  it("still retries the safe 503 PROVISIONING status path under waitForCapacity", async () => {
    vi.useFakeTimers();
    const client = new SIEClient("http://localhost:8080", {
      timeout: 30_000,
      provisionTimeout: 60_000,
    });

    mockFetch
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ error: { code: "PROVISIONING", message: "provisioning" } }), {
          status: 503,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          model: "m",
          text: "ok",
          finish_reason: "stop",
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
          attempt_id: "a",
        }),
      );

    const promise = client.generate("m", "hi", { maxNewTokens: 8, waitForCapacity: true });
    // DEFAULT_RETRY_DELAY = 5_000ms.
    await vi.advanceTimersByTimeAsync(5_000);
    const result = await promise;

    expect(result.text).toBe("ok");
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });

  it("still retries the safe 503 MODEL_LOADING status path under waitForCapacity", async () => {
    vi.useFakeTimers();
    const client = new SIEClient("http://localhost:8080", {
      timeout: 30_000,
      provisionTimeout: 60_000,
    });

    const modelLoading = new Response(
      JSON.stringify({ error: { code: "MODEL_LOADING", message: "loading" } }),
      {
        status: 503,
        headers: { "Content-Type": "application/json" },
      },
    );

    mockFetch.mockResolvedValueOnce(modelLoading).mockResolvedValueOnce(
      jsonResponse({
        model: "m",
        text: "loaded",
        finish_reason: "stop",
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        attempt_id: "a",
      }),
    );

    const promise = client.generate("m", "hi", { maxNewTokens: 8, waitForCapacity: true });
    // MODEL_LOADING_DEFAULT_DELAY = 5_000ms.
    await vi.advanceTimersByTimeAsync(5_000);
    const result = await promise;

    expect(result.text).toBe("loaded");
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });

  it("retries the safe 503 RESOURCE_EXHAUSTED pre-execution signal", async () => {
    vi.useFakeTimers();
    const client = new SIEClient("http://localhost:8080", {
      timeout: 30_000,
      provisionTimeout: 60_000,
    });

    mockFetch
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            error: {
              code: "RESOURCE_EXHAUSTED",
              message: "out of memory",
              param: "max_new_tokens",
            },
          }),
          { status: 503, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          model: "m",
          text: "recovered",
          finish_reason: "stop",
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
          attempt_id: "a",
        }),
      );

    const promise = client.generate("m", "hi", { maxNewTokens: 8 });
    // First OOM backoff is jittered but never exceeds the 5s base.
    await vi.advanceTimersByTimeAsync(5_000);
    const result = await promise;

    expect(result.text).toBe("recovered");
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });

  it("surfaces sustained RESOURCE_EXHAUSTED as ResourceExhaustedError", async () => {
    vi.useFakeTimers();
    const client = new SIEClient("http://localhost:8080", {
      timeout: 30_000,
      provisionTimeout: 60_000,
    });

    mockFetch.mockImplementation(() =>
      Promise.resolve(
        new Response(
          JSON.stringify({
            error: {
              code: "RESOURCE_EXHAUSTED",
              message: "out of memory",
              param: "max_new_tokens",
            },
          }),
          { status: 503, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );

    const promise = client.generate("m", "hi", { maxNewTokens: 8 });
    const errorPromise = promise.catch((error: unknown) => error);

    // Max backoff schedule (no Retry-After): ≤5s, ≤10s, ≤20s → ≤35s total.
    await vi.advanceTimersByTimeAsync(35_000);
    const error = await errorPromise;
    expect(error).toBeInstanceOf(ResourceExhaustedError);
    expect(error).toMatchObject({ param: "max_new_tokens" });

    // RESOURCE_EXHAUSTED_MAX_RETRIES = 3 → 4 requests (initial + 3 retries).
    expect(mockFetch).toHaveBeenCalledTimes(4);
  });

  it("does NOT retry a 504 gateway timeout even when waitForCapacity is true", async () => {
    // 504 is post-publish: a worker may already be generating. Retrying
    // could double-bill, so generate() must surface it terminally.
    const client = new SIEClient("http://localhost:8080", {
      timeout: 30_000,
      provisionTimeout: 60_000,
    });

    mockFetch.mockResolvedValue(
      new Response(
        JSON.stringify({ error: { code: "GATEWAY_TIMEOUT", message: "result deadline" } }),
        {
          status: 504,
          headers: {
            "Content-Type": "application/json",
            "x-sie-request-id": "req-generate-504",
          },
        },
      ),
    );

    await expect(
      client.generate("m", "hi", { maxNewTokens: 8, waitForCapacity: true }),
    ).rejects.toMatchObject({
      name: "ServerError",
      code: "GATEWAY_TIMEOUT",
      statusCode: 504,
      requestId: "req-generate-504",
      message: expect.stringMatching(/non-idempotent/),
    } satisfies Partial<ServerError>);

    // Crucially: the generate() invocation is not retried.
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });
});
