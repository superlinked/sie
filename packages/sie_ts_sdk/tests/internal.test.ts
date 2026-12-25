/**
 * Internal utilities tests focused on real user scenarios.
 *
 * These tests verify that:
 * 1. Retry logic with backoff works correctly for resilient requests
 * 2. GPU parameter parsing handles pool/gpu format correctly
 * 3. Response parsing correctly transforms wire format to SDK types
 * 4. Capacity info parsing correctly handles gateway health responses
 */

import { describe, expect, it } from "vitest";
import { RequestError } from "../src/errors.js";
import { DEFAULT_PROVISION_TIMEOUT } from "../src/internal/constants.js";
import {
  getErrorCode,
  handleError,
  parseCapacityInfo,
  parseExtractResult,
  parseExtractResults,
  parseGenerateResult,
  parseGpuParam,
} from "../src/internal/parsing.js";
import { computeBackoffWithJitter, getRetryAfter } from "../src/internal/retry.js";
import { packMessage } from "../src/msgpack.js";

describe("Default provision timeout", () => {
  it("matches the Python SDK's DEFAULT_PROVISION_TIMEOUT_S (900s)", () => {
    // Parity with packages/sie_sdk/src/sie_sdk/client/_shared.py —
    // cold loads / scale-from-zero can take 5-15 minutes; a shorter TS
    // budget made requests fail in TS that succeed in Python.
    expect(DEFAULT_PROVISION_TIMEOUT).toBe(900_000);
  });
});

describe("Retry logic - exponential backoff with jitter", () => {
  it("should return delay within expected range for first attempt", () => {
    // First attempt (attempt=0) should have delay between 0 and baseDelay
    const delays: number[] = [];
    for (let i = 0; i < 100; i++) {
      delays.push(computeBackoffWithJitter(0, 1000, 30000));
    }

    // All delays should be between 0 and 1000 (baseDelay)
    for (const delay of delays) {
      expect(delay).toBeGreaterThanOrEqual(0);
      expect(delay).toBeLessThanOrEqual(1000);
    }
  });

  it("should increase delay range with each attempt (exponential)", () => {
    // Collect max delays for each attempt level
    const maxDelays: number[] = [];
    for (let attempt = 0; attempt < 5; attempt++) {
      let maxDelay = 0;
      for (let i = 0; i < 100; i++) {
        const delay = computeBackoffWithJitter(attempt, 1000, 30000);
        if (delay > maxDelay) maxDelay = delay;
      }
      maxDelays.push(maxDelay);
    }

    // Max delays should generally increase with attempt number
    // (due to randomness, we check the trend is upward)
    const delay0 = maxDelays[0] ?? 0;
    const delay1 = maxDelays[1] ?? 0;
    const delay3 = maxDelays[3] ?? 0;
    expect(delay1).toBeGreaterThan(delay0 * 0.5);
    expect(delay3).toBeGreaterThan(delay1 * 0.5);
  });

  it("should respect max delay cap", () => {
    // Even with many attempts, should never exceed maxDelay
    const maxDelay = 5000;
    for (let attempt = 0; attempt < 20; attempt++) {
      for (let i = 0; i < 50; i++) {
        const delay = computeBackoffWithJitter(attempt, 1000, maxDelay);
        expect(delay).toBeLessThanOrEqual(maxDelay);
      }
    }
  });

  it("should add jitter to prevent thundering herd", () => {
    // Same attempt number should produce different delays (jitter)
    const delays = new Set<number>();
    for (let i = 0; i < 20; i++) {
      delays.add(computeBackoffWithJitter(3, 1000, 30000));
    }

    // With jitter, we should get many different values
    expect(delays.size).toBeGreaterThan(10);
  });

  it("should use defaults when not specified", () => {
    // Should work with defaults (5s base, 30s max - matches Python SDK)
    const delay = computeBackoffWithJitter(0);
    expect(delay).toBeGreaterThanOrEqual(0);
    expect(delay).toBeLessThanOrEqual(5000);
  });
});

describe("Retry-After header parsing", () => {
  it("should parse integer seconds", () => {
    const delay = getRetryAfter("5");
    expect(delay).toBe(5000); // 5 seconds in ms
  });

  it("should parse large integer seconds", () => {
    const delay = getRetryAfter("300");
    expect(delay).toBe(300000); // 5 minutes in ms
  });

  it("should return undefined for null header", () => {
    const delay = getRetryAfter(null);
    expect(delay).toBeUndefined();
  });

  it("should return undefined for empty header", () => {
    const delay = getRetryAfter("");
    expect(delay).toBeUndefined();
  });

  it("should honor zero as retry-immediately (0ms)", () => {
    // `Retry-After: 0` means "retry immediately" per the HTTP spec; it
    // must return 0, not undefined (which would fall back to the default
    // delay).
    const delay = getRetryAfter("0");
    expect(delay).toBe(0);
  });

  it("should return undefined for negative value", () => {
    const delay = getRetryAfter("-5");
    expect(delay).toBeUndefined();
  });

  it("should parse HTTP date format", () => {
    // Set a date 10 seconds in the future
    const futureDate = new Date(Date.now() + 10000);
    const httpDate = futureDate.toUTCString();

    const delay = getRetryAfter(httpDate);

    // Should be approximately 10 seconds (within 1s tolerance)
    expect(delay).toBeDefined();
    expect(delay).toBeGreaterThan(8000);
    expect(delay).toBeLessThan(12000);
  });

  it("should treat a past date as retry-immediately (0ms)", () => {
    const pastDate = new Date(Date.now() - 10000);
    const httpDate = pastDate.toUTCString();

    const delay = getRetryAfter(httpDate);
    expect(delay).toBe(0);
  });

  it("should return undefined for invalid format", () => {
    const delay = getRetryAfter("not-a-valid-value");
    expect(delay).toBeUndefined();
  });
});

describe("GPU parameter parsing", () => {
  it("should parse simple GPU type", () => {
    // User scenario: "I just want to use any L4 GPU"
    const result = parseGpuParam("l4");

    expect(result.gpu).toBe("l4");
    expect(result.pool).toBeUndefined();
  });

  it("should parse pool/gpu format", () => {
    // User scenario: "I want to use L4 from my dedicated pool"
    const result = parseGpuParam("eval-bench/l4");

    expect(result.pool).toBe("eval-bench");
    expect(result.gpu).toBe("l4");
  });

  it("should handle various GPU types", () => {
    const gpuTypes = ["l4", "a100-40gb", "a100-80gb", "h100", "t4"];

    for (const gpu of gpuTypes) {
      const result = parseGpuParam(gpu);
      expect(result.gpu).toBe(gpu);
    }
  });

  it("should handle various pool names", () => {
    const pools = ["prod", "staging", "eval-bench", "my_custom_pool", "pool123"];

    for (const pool of pools) {
      const result = parseGpuParam(`${pool}/l4`);
      expect(result.pool).toBe(pool);
      expect(result.gpu).toBe("l4");
    }
  });

  it("should handle pool names with special characters", () => {
    // Pool names might have hyphens, underscores
    const result = parseGpuParam("my-eval_pool/a100-80gb");

    expect(result.pool).toBe("my-eval_pool");
    expect(result.gpu).toBe("a100-80gb");
  });

  it("should treat multiple slashes as no pool (invalid format)", () => {
    // Edge case: what if there are multiple slashes?
    // This is an invalid format - we only expect "pool/gpu" with exactly one slash
    const result = parseGpuParam("pool/with/slash/l4");

    // Current implementation requires exactly 2 parts, otherwise no pool
    expect(result.pool).toBeUndefined();
    expect(result.gpu).toBe("pool/with/slash/l4");
  });
});

describe("Real-world retry scenarios", () => {
  it("should provide reasonable delays for provisioning retries", () => {
    // User scenario: GPU is provisioning, need to retry with backoff
    // Typical provisioning takes 30-60 seconds, we should have reasonable delays

    const delays: number[] = [];
    for (let attempt = 0; attempt < 10; attempt++) {
      delays.push(computeBackoffWithJitter(attempt, 5000, 30000));
    }

    // First few attempts should be quick (under 10s each)
    expect(delays[0]).toBeLessThan(5000);
    expect(delays[1]).toBeLessThan(10000);

    // Later attempts should back off more
    expect(delays[5]).toBeLessThan(30000);

    // Total wait over 10 retries should be reasonable for provisioning
    const totalWait = delays.reduce((a, b) => a + b, 0);
    expect(totalWait).toBeLessThan(300000); // Under 5 minutes total
  });

  it("should respect server Retry-After hint when provided", () => {
    // Server says retry after 10 seconds
    const serverHint = getRetryAfter("10");

    expect(serverHint).toBe(10000);

    // This should take precedence over computed backoff
    const computedDelay = computeBackoffWithJitter(0, 1000, 30000);
    expect(serverHint).toBeGreaterThan(computedDelay);
  });
});

describe("handleError (gateway / FastAPI bodies)", () => {
  it("reads nested FastAPI-style detail (gateway 4xx/5xx)", async () => {
    const res = new Response(
      JSON.stringify({
        detail: { code: "MODEL_NOT_FOUND", message: "Model 'x' not found" },
      }),
      { status: 404, headers: { "Content-Type": "application/json" } },
    );
    await expect(handleError(res)).rejects.toMatchObject({
      name: "RequestError",
      message: "Model 'x' not found",
      code: "MODEL_NOT_FOUND",
      statusCode: 404,
    });
  });

  it("uses a non-sensitive fallback for a non-string nested error message", async () => {
    const res = new Response(
      JSON.stringify({
        detail: {
          code: "INTERNAL_ERROR",
          message: { private: "message-secret" },
          param: "param-secret",
        },
      }),
      { status: 500, headers: { "Content-Type": "application/json" } },
    );

    try {
      await handleError(res);
      throw new Error("expected handleError to throw");
    } catch (error) {
      expect(error).toMatchObject({
        name: "ServerError",
        message: "Request failed",
        code: "INTERNAL_ERROR",
        param: "param-secret",
      });
      expect((error as Error).message).not.toContain("message-secret");
      expect((error as Error).message).not.toContain("param-secret");
    }
  });

  it("carries the x-sie-request-id header onto typed errors (#3136)", async () => {
    const res = new Response(
      JSON.stringify({
        detail: { code: "empty_model_output", message: "model produced no visible output text" },
      }),
      {
        status: 500,
        headers: { "Content-Type": "application/json", "x-sie-request-id": "req-http-1" },
      },
    );
    await expect(handleError(res)).rejects.toMatchObject({
      name: "ServerError",
      code: "empty_model_output",
      statusCode: 500,
      requestId: "req-http-1",
    });
  });

  it("reads 503 PROVISIONING error envelope", async () => {
    const res = new Response(
      JSON.stringify({
        error: {
          code: "PROVISIONING",
          message:
            "Capacity for model 'BAAI/bge-m3' is starting. Retry after the number of seconds in Retry-After.",
        },
      }),
      {
        status: 503,
        headers: { "Content-Type": "application/json", "Retry-After": "5" },
      },
    );
    await expect(handleError(res, "l4")).rejects.toMatchObject({
      name: "ProvisioningError",
      message:
        "Capacity for model 'BAAI/bge-m3' is starting. Retry after the number of seconds in Retry-After.",
      gpu: "l4",
      retryAfter: 5000,
    });
  });

  it("prefers X-SIE-Error-Code for OpenAI provisioning envelopes", async () => {
    const res = new Response(
      JSON.stringify({
        error: {
          code: "provisioning",
          message: "Provisioning in progress.",
        },
      }),
      {
        status: 503,
        headers: {
          "Content-Type": "application/json",
          "Retry-After": "5",
          "X-SIE-Error-Code": "PROVISIONING",
        },
      },
    );

    expect(await getErrorCode(res.clone())).toBe("PROVISIONING");
    await expect(handleError(res, "l4")).rejects.toMatchObject({
      name: "ProvisioningError",
      message: "Provisioning in progress.",
      gpu: "l4",
      retryAfter: 5000,
    });
  });

  it("parses HTTP-date Retry-After for 503 PROVISIONING", async () => {
    const retryAt = new Date(Date.now() + 60_000).toUTCString();
    const res = new Response(
      JSON.stringify({
        error: {
          code: "PROVISIONING",
          message: "Provisioning in progress.",
        },
      }),
      {
        status: 503,
        headers: { "Content-Type": "application/json", "Retry-After": retryAt },
      },
    );

    try {
      await handleError(res, "l4");
      throw new Error("expected handleError to throw");
    } catch (err) {
      expect(err).toMatchObject({
        name: "ProvisioningError",
        message: "Provisioning in progress.",
        gpu: "l4",
      });
      expect((err as { retryAfter?: number }).retryAfter).toBeGreaterThan(0);
      expect((err as { retryAfter?: number }).retryAfter).toBeLessThanOrEqual(60_000);
    }
  });

  it("reads SDK-style error object (503)", async () => {
    const res = new Response(
      JSON.stringify({
        error: { code: "MODEL_LOADING", message: "Model is loading" },
      }),
      { status: 503, headers: { "Content-Type": "application/json" } },
    );
    await expect(handleError(res)).rejects.toMatchObject({
      name: "ServerError",
      message: "Model is loading",
      code: "MODEL_LOADING",
      statusCode: 503,
    });
  });

  // /v1/embeddings returns the OpenAI {error:{message,type,param,code}}
  // envelope on every error path. A SIE SDK user hitting
  // it directly must still get a typed error with the parsed `code`.
  it("reads OpenAI {error:{type,param,code}} envelope (embeddings 4xx)", async () => {
    const res = new Response(
      JSON.stringify({
        error: {
          message: 'field "model" is required',
          type: "invalid_request_error",
          param: "model",
          code: "invalid_request",
        },
      }),
      { status: 400, headers: { "Content-Type": "application/json" } },
    );
    await expect(handleError(res)).rejects.toMatchObject({
      name: "RequestError",
      message: 'field "model" is required',
      code: "invalid_request",
      statusCode: 400,
      param: "model",
    });
  });

  it("reads OpenAI envelope for translated inner-encode 5xx (embeddings)", async () => {
    const res = new Response(
      JSON.stringify({
        error: {
          message: "queue unavailable",
          type: "server_error",
          param: null,
          code: "transport_failure",
        },
      }),
      { status: 503, headers: { "Content-Type": "application/json" } },
    );
    await expect(handleError(res)).rejects.toMatchObject({
      name: "ServerError",
      message: "queue unavailable",
      code: "transport_failure",
      statusCode: 503,
      param: null,
    });
  });

  it("preserves nullable/string param from msgpack and rejects other types", async () => {
    const msgpack = new Response(
      packMessage({
        error: {
          message: "bad sampling field",
          code: "unsupported_field",
          param: "top_k",
        },
      }),
      { status: 400, headers: { "Content-Type": "application/msgpack" } },
    );
    await expect(handleError(msgpack)).rejects.toMatchObject({
      name: "RequestError",
      code: "unsupported_field",
      param: "top_k",
    });

    const malformed = new Response(
      JSON.stringify({
        error: { message: "bad field", code: "unsupported_field", param: { field: "top_k" } },
      }),
      { status: 400, headers: { "Content-Type": "application/json" } },
    );
    await expect(handleError(malformed)).rejects.toMatchObject({
      name: "RequestError",
      param: undefined,
    });
  });

  it("supports legacy string detail", async () => {
    const res = new Response(JSON.stringify({ detail: "Not allowed" }), {
      status: 403,
      headers: { "Content-Type": "application/json" },
    });
    await expect(handleError(res)).rejects.toMatchObject({
      name: "RequestError",
      message: "Not allowed",
      statusCode: 403,
    });
  });
});

describe("handleError text of other bodies", () => {
  async function messageOf(body: string, init: ResponseInit = {}): Promise<string> {
    const response = new Response(body, { status: 502, statusText: "", ...init });
    const error = await handleError(response).catch((caught: unknown) => caught);
    return (error as Error).message;
  }

  it.each([
    ["plain text", "upstream\r\ntimed out\n", "upstream  timed out"],
    ["HTML", "<html><h1>502</h1></html>", "<html><h1>502</h1></html>"],
    ["a string error", '{"error":"wrong key"}', "wrong key"],
    ["a string detail", '{"detail":"wrong key"}', "wrong key"],
    ["a string detail with a code", '{"detail":"wrong key","code":"X"}', "wrong key"],
    [
      "a FastAPI detail list",
      '{"detail":[{"loc":["body","items"],"msg":"required"}]}',
      '[{"loc":["body","items"],"msg":"required"}]',
    ],
    ["an empty body", "", "HTTP 502"],
    ["an object without text", '{"other":"x"}', "HTTP 502"],
  ])("shows %s", async (_label, body, message) => {
    expect(await messageOf(body)).toBe(message);
  });

  it("shortens a long body", async () => {
    expect(await messageOf("x".repeat(10_000))).toHaveLength(2048);
  });

  it("does not show a msgpack body as text", async () => {
    const headers = { "Content-Type": "application/msgpack" };
    expect(await messageOf("\x81\xa1", { headers })).toBe("HTTP 502");
  });

  it.each([301, 303, 304])("throws a RequestError for a %i", async (status) => {
    const response = new Response(null, { status, headers: { Location: "https://x.example/t" } });
    await expect(handleError(response)).rejects.toMatchObject({
      name: "RequestError",
      statusCode: status,
      message: `Unexpected HTTP redirect (status=${status})`,
    });
  });

  it.each([
    [500, undefined, "ServerError"],
    [503, "ACCOUNT_STATE_UNAVAILABLE", "AccountStateUnavailableError"],
  ])("keeps the Retry-After of a %i %s", async (status, code, name) => {
    const response = new Response(JSON.stringify({ error: { code, message: "later" } }), {
      status,
      headers: { "Retry-After": "2" },
    });
    await expect(handleError(response)).rejects.toMatchObject({ name, retryAfter: 2_000 });
  });
});

describe("Capacity info parsing", () => {
  it("should parse gateway health response", () => {
    const wireData = {
      status: "healthy",
      type: "gateway",
      cluster: {
        worker_count: 3,
        gpu_count: 3,
        models_loaded: 5,
      },
      configured_gpu_types: ["l4", "a100-80gb"],
      live_gpu_types: ["l4"],
      workers: [
        {
          url: "http://worker1:8080",
          gpu: "l4",
          gpu_count: 4,
          ready_gpu_slots: 3,
          healthy: true,
          queue_depth: 5,
          pending_cost: 128,
          inflight_batches: 2,
          loaded_models: ["bge-m3", "e5-large"],
        },
        {
          url: "http://worker2:8080",
          gpu: "l4",
          healthy: true,
          queue_depth: 3,
          loaded_models: ["bge-m3"],
        },
      ],
    };

    const result = parseCapacityInfo(wireData);

    expect(result.status).toBe("healthy");
    expect(result.workerCount).toBe(3);
    expect(result.gpuCount).toBe(3);
    expect(result.modelsLoaded).toBe(5);
    expect(result.configuredGpuTypes).toEqual(["l4", "a100-80gb"]);
    expect(result.liveGpuTypes).toEqual(["l4"]);
    expect(result.workers).toHaveLength(2);
    expect(result.workers[0]?.url).toBe("http://worker1:8080");
    expect(result.workers[0]?.gpu).toBe("l4");
    expect(result.workers[0]?.gpuCount).toBe(4);
    expect(result.workers[0]?.readyGpuSlots).toBe(3);
    expect(result.workers[0]?.healthy).toBe(true);
    expect(result.workers[0]?.queueDepth).toBe(5);
    expect(result.workers[0]?.pendingCost).toBe(128);
    expect(result.workers[0]?.inflightBatches).toBe(2);
    expect(result.workers[0]?.loadedModels).toEqual(["bge-m3", "e5-large"]);
  });

  it("should filter workers by GPU when specified", () => {
    const wireData = {
      status: "healthy",
      type: "gateway",
      cluster: {
        worker_count: 4,
        gpu_count: 4,
        models_loaded: 5,
      },
      workers: [
        { url: "http://worker1:8080", gpu: "l4", healthy: true, queue_depth: 0, loaded_models: [] },
        { url: "http://worker2:8080", gpu: "l4", healthy: true, queue_depth: 0, loaded_models: [] },
        {
          url: "http://worker3:8080",
          gpu: "a100-80gb",
          healthy: true,
          queue_depth: 0,
          loaded_models: [],
        },
        {
          url: "http://worker4:8080",
          gpu: "a100-80gb",
          healthy: true,
          queue_depth: 0,
          loaded_models: [],
        },
      ],
    };

    // Filter for L4 only
    const l4Result = parseCapacityInfo(wireData, "l4");
    expect(l4Result.workers).toHaveLength(2);
    expect(l4Result.workerCount).toBe(2); // Uses filtered count when GPU specified

    // Filter for A100
    const a100Result = parseCapacityInfo(wireData, "a100-80gb");
    expect(a100Result.workers).toHaveLength(2);
    expect(a100Result.workerCount).toBe(2);
  });

  it("should handle missing optional fields", () => {
    const minimalData = {
      status: "no_workers",
    };

    const result = parseCapacityInfo(minimalData);

    expect(result.status).toBe("no_workers");
    expect(result.workerCount).toBe(0);
    expect(result.gpuCount).toBe(0);
    expect(result.modelsLoaded).toBe(0);
    expect(result.configuredGpuTypes).toEqual([]);
    expect(result.liveGpuTypes).toEqual([]);
    expect(result.workers).toEqual([]);
  });

  it("should handle case-insensitive GPU filtering", () => {
    const wireData = {
      status: "healthy",
      workers: [
        { url: "http://worker1:8080", gpu: "L4", healthy: true, queue_depth: 0, loaded_models: [] },
        { url: "http://worker2:8080", gpu: "l4", healthy: true, queue_depth: 0, loaded_models: [] },
      ],
    };

    // Filter with lowercase should match both
    const result = parseCapacityInfo(wireData, "l4");
    expect(result.workers).toHaveLength(2);
  });
});

describe("parseExtractResult", () => {
  it("preserves structured data and stable item errors", () => {
    const result = parseExtractResult({
      id: "page-1",
      entities: [],
      data: { processedPages: 3 },
      error: {
        code: "INFERENCE_ERROR",
        message: "Document export failed",
      },
    });

    expect(result.data).toEqual({ processedPages: 3 });
    expect(result.error).toEqual({
      code: "INFERENCE_ERROR",
      message: "Document export failed",
    });
  });

  it.each(["not-an-error-object", { code: "INFERENCE_ERROR" }, { code: " ", message: "\t" }])(
    "preserves malformed item failures",
    (error) => {
      const result = parseExtractResult({
        id: "page-1",
        entities: [],
        error: error as never,
      });

      expect(result.error).toEqual({
        code: "INTERNAL_ERROR",
        message: "Malformed extraction item error",
      });
    },
  );
});

describe("parseExtractResults malformed responses", () => {
  const rows: Record<string, [string, Record<string, unknown>]> = {
    entities: ["entity", { text: "Apple", label: "org", score: 0.9 }],
    relations: ["relation", { head: "Apple", tail: "Jobs", relation: "founded_by", score: 0.8 }],
    classifications: ["classification", { label: "tech", score: 0.7 }],
    objects: ["object", { label: "cat", score: 0.6, bbox: [1, 2, 3, 4] }],
  };

  function malformed(items: unknown, context?: Parameters<typeof parseExtractResults>[1]) {
    try {
      parseExtractResults(items, context);
    } catch (error) {
      expect(error).toBeInstanceOf(RequestError);
      expect((error as Error).cause).toBeUndefined();
      return error as RequestError;
    }
    throw new Error("expected parseExtractResults to throw");
  }

  const missingKeyCases = Object.entries(rows).flatMap(([kind, [singular, row]]) =>
    Object.keys(row).map((key) => [kind, singular, key] as const),
  );
  it.each(missingKeyCases)("rejects a %s row without %s %s", (kind, singular, key) => {
    const row = Object.fromEntries(
      Object.entries(rows[kind]?.[1] ?? {}).filter(([k]) => k !== key),
    );
    expect(malformed([{ id: "a", [kind]: [row] }]).message).toBe(
      `Malformed extract response: ${singular} ${key} is missing`,
    );
  });

  const containerCases = Object.keys(rows).flatMap((kind) =>
    [null, {}, "rows", [1], [null], [["text"]], [new Float32Array([1])]].map(
      (value) => [kind, value] as const,
    ),
  );
  it.each(containerCases)("rejects %s that is not a list of objects: %j", (kind, value) => {
    expect(malformed([{ id: "a", [kind]: value }]).message).toBe(
      `Malformed extract response: ${kind} is not a list of objects`,
    );
  });

  it.each([undefined, null, {}, "items", [1], [null], [["entities"]]])(
    "rejects items that are not a list of objects: %j",
    (items) => {
      expect(malformed(items).message).toBe(
        "Malformed extract response: items is not a list of objects",
      );
    },
  );

  it.each([undefined, [{ entities: null }], [{ entities: [{ text: "Apple", label: "org" }] }]])(
    "attaches the given request metadata and status code: %j",
    (items) => {
      const error = malformed(items, { statusCode: 200, request: { id: "req-1" } });
      expect(error.statusCode).toBe(200);
      expect(error.request).toEqual({ id: "req-1" });
      expect(error.requestId).toBe("req-1");
    },
  );

  it("passes required values through unchecked", () => {
    const [result] = parseExtractResults([
      {
        entities: [{ text: 1, label: null, score: "0.9" }],
        relations: [{ head: 1, tail: 2, relation: 3, score: true }],
        classifications: [{ label: 1, score: null }],
        objects: [{ label: 1, score: "high", bbox: "box" }],
      },
    ]);
    expect(result?.entities[0]?.score).toBe("0.9");
    expect(result?.relations[0]?.score).toBe(true);
    expect(result?.classifications[0]?.score).toBeNull();
    expect(result?.objects[0]?.bbox).toBe("box");
  });
});

describe("parseGenerateResult usage coercion (BUG 13c)", () => {
  // REGRESSION: non-numeric / non-integer usage counts must NOT leak into the
  // typed `number` fields. A string slips past `?? 0` (only null/undefined are
  // caught) and a float must be truncated, mirroring the Python SDK's int coercion.
  it("coerces non-numeric / non-integer token counts to safe integers", () => {
    const result = parseGenerateResult({
      model: "m",
      text: "hi",
      usage: { prompt_tokens: "5", completion_tokens: 3.9, total_tokens: null },
    });
    expect(result.usage).toEqual({
      promptTokens: 0,
      completionTokens: 3,
      totalTokens: 0,
    });
  });

  it("preserves valid integer token counts", () => {
    const result = parseGenerateResult({
      model: "m",
      text: "hi",
      usage: { prompt_tokens: 4, completion_tokens: 2, total_tokens: 6 },
    });
    expect(result.usage).toEqual({
      promptTokens: 4,
      completionTokens: 2,
      totalTokens: 6,
    });
  });
});

describe("generation cached prompt tokens", () => {
  it("surfaces prompt_tokens_details.cached_tokens", () => {
    const result = parseGenerateResult({
      model: "m",
      text: "ok",
      usage: {
        prompt_tokens: 90,
        completion_tokens: 3,
        total_tokens: 93,
        prompt_tokens_details: { cached_tokens: 64 },
      },
    });
    expect(result.usage.cachedPromptTokens).toBe(64);
  });

  it.each([
    undefined,
    {},
    { cached_tokens: -1 },
    { cached_tokens: 1.5 },
    { cached_tokens: "64" },
    [64],
  ])("omits an absent or malformed count (%j)", (details) => {
    const result = parseGenerateResult({
      model: "m",
      text: "ok",
      usage: { prompt_tokens: 90, prompt_tokens_details: details },
    });
    expect(result.usage).not.toHaveProperty("cachedPromptTokens");
  });
});

describe("generation reasoning tokens", () => {
  it.each([0, 32])("surfaces completion_tokens_details.reasoning_tokens (%j)", (reasoning) => {
    const result = parseGenerateResult({
      model: "m",
      text: "",
      usage: {
        prompt_tokens: 9,
        completion_tokens: 40,
        total_tokens: 49,
        completion_tokens_details: { reasoning_tokens: reasoning },
      },
    });
    expect(result.usage.reasoningTokens).toBe(reasoning);
    expect(result.usage.completionTokens).toBe(40);
  });

  it.each([
    undefined,
    {},
    { reasoning_tokens: -1 },
    { reasoning_tokens: 1.5 },
    { reasoning_tokens: "32" },
    [32],
  ])("omits an absent or malformed count (%j)", (details) => {
    const result = parseGenerateResult({
      model: "m",
      text: "ok",
      usage: { prompt_tokens: 9, completion_tokens_details: details },
    });
    expect(result.usage).not.toHaveProperty("reasoningTokens");
  });
});

describe("authoritative generation image usage", () => {
  it.each([1, 2])("preserves %i observed images", (images) => {
    const result = parseGenerateResult({ model: "m", text: "ok", usage: { images } });
    expect(result.usage.images).toBe(images);
  });
  it.each([undefined, null, 0, -1, 1.5, "1", true, Number.MAX_SAFE_INTEGER + 1])(
    "omits missing or malformed image usage %s",
    (images) => {
      const result = parseGenerateResult({ model: "m", text: "ok", usage: { images } });
      expect(result.usage).not.toHaveProperty("images");
    },
  );
});
