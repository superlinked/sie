import { beforeEach, describe, expect, it, vi } from "vitest";
import { SIEClient } from "../src/client.js";
import { buildJobBody } from "../src/jobs.js";
import { packMessage } from "../src/msgpack.js";

const mockFetch = vi.fn();
vi.stubGlobal("fetch", mockFetch);

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const SUBMIT_RESP = {
  id: "job-1",
  object: "job",
  operation: "encode",
  model: "BAAI/bge-m3",
  state: "queued",
  total_items: 2,
  chunks: 1,
  preflight: { estimated_credits: 64 },
};

describe("buildJobBody (pure slot mapping)", () => {
  it("maps an inline list to items", () => {
    expect(buildJobBody({ source: ["a", "b"], model: "m" })).toEqual({
      operation: "encode",
      model: "m",
      items: [{ text: "a" }, { text: "b" }],
    });
  });

  it("rejects unavailable schedule / watch triggers", () => {
    expect(() => buildJobBody({ source: ["a"], model: "m", when: "schedule:*/5 * * * *" })).toThrow(
      /not available/,
    );
    expect(() => buildJobBody({ source: ["a"], model: "m", when: "watch:s3://in" })).toThrow(
      /not available/,
    );
  });

  it.each(["postgres://warehouse?query=x", "s3://bucket/in/", "upload://file-abc"])(
    "refuses the URI source %s",
    (source) => {
      expect(() => buildJobBody({ source, model: "m" })).toThrow(/source must be inline items/);
    },
  );

  it("keeps listed text that contains a URI", () => {
    expect(buildJobBody({ source: ["see https://example.com"], model: "m" }).items).toEqual([
      { text: "see https://example.com" },
    ]);
  });

  it("omits the return sink and refuses any other", () => {
    expect(buildJobBody({ source: ["a"], model: "m", sink: "return" })).not.toHaveProperty("sink");
    for (const sink of ["inplace", "postgres://wh?table=vecs", "upload://"]) {
      expect(() => buildJobBody({ source: ["a"], model: "m", sink })).toThrow(/sink must be/);
    }
  });

  it("forwards op inputs via options as-is (op matrix)", () => {
    // score: options.query rides untouched.
    const score = buildJobBody({
      source: ["some text"],
      model: "m",
      operation: "score",
      options: { query: "rank these documents" },
    });
    expect(score.options).toEqual({ query: "rank these documents" });

    // extract: labels + output_schema forwarded.
    const extract = buildJobBody({
      source: ["some text"],
      model: "m",
      operation: "extract",
      options: { labels: ["PERSON", "ORG"], output_schema: { type: "object" } },
    });
    expect(extract.options).toEqual({
      labels: ["PERSON", "ORG"],
      output_schema: { type: "object" },
    });

    // Absent / empty options stay off the wire (additive-only).
    expect(buildJobBody({ source: ["a"], model: "m" }).options).toBeUndefined();
    expect(buildJobBody({ source: ["a"], model: "m", options: {} }).options).toBeUndefined();
  });
});

describe("client.jobs", () => {
  beforeEach(() => mockFetch.mockClear());

  it("submit posts the inline body to /v1/jobs", async () => {
    mockFetch.mockResolvedValueOnce(jsonResponse(SUBMIT_RESP, 201));
    const client = new SIEClient("http://gw:8080", { apiKey: "sk-sie-x" });
    const result = await client.jobs.submit({ source: ["a", "b"], model: "BAAI/bge-m3" });
    expect(result.id).toBe("job-1");
    const [url, init] = mockFetch.mock.calls[0];
    expect(url).toBe("http://gw:8080/v1/jobs");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({
      operation: "encode",
      model: "BAAI/bge-m3",
      items: [{ text: "a" }, { text: "b" }],
    });
    expect(init.headers.Authorization).toBe("Bearer sk-sie-x");
  });

  it("submit forwards score query and extract labels via options", async () => {
    mockFetch.mockResolvedValueOnce(jsonResponse(SUBMIT_RESP, 201));
    const client = new SIEClient("http://gw:8080");
    await client.jobs.submit({
      source: ["some text"],
      model: "BAAI/bge-m3",
      operation: "score",
      options: { query: "rank these documents" },
    });
    const scoreBody = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(scoreBody.operation).toBe("score");
    expect(scoreBody.options).toEqual({ query: "rank these documents" });

    mockFetch.mockResolvedValueOnce(jsonResponse(SUBMIT_RESP, 201));
    await client.jobs.submit({
      source: ["some text"],
      model: "urchade/gliner_small-v2.1",
      operation: "extract",
      options: { labels: ["PERSON", "ORG"] },
    });
    const extractBody = JSON.parse(mockFetch.mock.calls[1][1].body);
    expect(extractBody.operation).toBe("extract");
    expect(extractBody.options).toEqual({ labels: ["PERSON", "ORG"] });
  });

  it("submit refuses a URI source before fetch", async () => {
    const client = new SIEClient("http://gw:8080");
    await expect(
      client.jobs.submit({ source: "postgres://warehouse?query=x", model: "m" }),
    ).rejects.toThrow(/source must be inline items/);
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it.each([
    ["connection", "warehouse"],
    ["sinkConnection", "warehouse"],
    ["fieldMap", { id_field: "id" }],
    ["outputField", "embedding"],
    ["execution", "plan"],
    ["idempotencyKey", "key-1"],
  ])("submit refuses the removed option %s before fetch", async (name, value) => {
    const client = new SIEClient("http://gw:8080");
    const inline = { source: ["a"], model: "m" };
    await expect(client.jobs.submit({ ...inline, [name]: value })).rejects.toThrow(
      `no longer accepts ${name};`,
    );
    expect(mockFetch).not.toHaveBeenCalled();

    for (const unset of [null, undefined]) {
      mockFetch.mockResolvedValueOnce(jsonResponse(SUBMIT_RESP, 201));
      await client.jobs.submit({ ...inline, [name]: unset });
      expect(JSON.parse(mockFetch.mock.lastCall?.[1].body)).toEqual({
        operation: "encode",
        model: "m",
        items: [{ text: "a" }],
      });
    }
  });

  it("submit sends no Idempotency-Key header", async () => {
    mockFetch.mockResolvedValueOnce(jsonResponse(SUBMIT_RESP, 201));
    const client = new SIEClient("http://gw:8080");
    await client.jobs.submit({ source: ["a"], model: "m" });
    expect(mockFetch.mock.calls[0][1].headers["Idempotency-Key"]).toBeUndefined();
  });

  it("get and cancel hit the expected URLs", async () => {
    mockFetch.mockResolvedValueOnce(jsonResponse({ id: "job-1", state: "running" }));
    const client = new SIEClient("http://gw:8080");
    await client.jobs.get("job-1");
    expect(mockFetch.mock.calls[0][0]).toBe("http://gw:8080/v1/jobs/job-1");

    mockFetch.mockResolvedValueOnce(jsonResponse({ id: "job-1", state: "cancelled" }));
    const out = await client.jobs.cancel("job-1");
    expect(out.state).toBe("cancelled");
    expect(mockFetch.mock.calls[1][0]).toBe("http://gw:8080/v1/jobs/job-1/cancel");
    expect(mockFetch.mock.calls[1][1].method).toBe("POST");
  });

  it("list returns the data array", async () => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({ object: "list", data: [{ id: "job-1" }, { id: "job-2" }] }),
    );
    const client = new SIEClient("http://gw:8080");
    const jobs = await client.jobs.list();
    expect(jobs.map((j) => j.id)).toEqual(["job-1", "job-2"]);
    expect(mockFetch.mock.calls[0][0]).toBe("http://gw:8080/v1/jobs");
  });

  it("results reads http refs and decodes per-item embeddings", async () => {
    const chunkBytes = packMessage([
      {
        success: true,
        id: "0",
        units: { input_tokens: 5 },
        result_msgpack: packMessage({ dense: { dims: 4, values: [0.1, 0.2, 0.3, 0.4] } }),
      },
    ]);
    const job = {
      id: "job-1",
      state: "succeeded",
      total_items: 1,
      settled_credits: 5,
      output: {
        kind: "refs",
        chunks: [{ seq: 0, items: 1, state: "succeeded", ref: "http://refs.local/c0" }],
      },
    };
    mockFetch
      .mockResolvedValueOnce(jsonResponse(job))
      .mockResolvedValueOnce(new Response(chunkBytes, { status: 200 }));

    const client = new SIEClient("http://gw:8080");
    const results = await client.jobs.results("job-1");
    // snake_case throughout (matches the wire + the Python SDK + JobStatus).
    expect(results.job_id).toBe("job-1");
    expect(results.total_items).toBe(1);
    expect(results.settled_credits).toBe(5);
    expect(results.retrieved).toBe(1);
    expect(results.dims).toBe(4);
    expect(Array.from(results.items[0].dense as number[])).toEqual([0.1, 0.2, 0.3, 0.4]);
  });

  it("results carry decimal credits when reported and leave them absent otherwise", async () => {
    const chunkBytes = packMessage([
      {
        success: true,
        id: "0",
        units: { input_tokens: 5 },
        result_msgpack: packMessage({ dense: { dims: 2, values: [0.1, 0.2] } }),
      },
    ]);
    for (const [settled, charged] of [
      ["5.140000", "5.140000"],
      [undefined, undefined],
    ] as const) {
      const job = {
        id: "job-1",
        state: "succeeded",
        total_items: 1,
        settled_credits: 5,
        ...(settled !== undefined ? { settled_credits_decimal: settled } : {}),
        output: {
          kind: "refs",
          chunks: [
            {
              seq: 0,
              items: 1,
              state: "succeeded",
              ref: "http://refs.local/c0",
              credits_charged: 5,
              rate_book_version: "v1",
              ...(charged !== undefined ? { credits_charged_decimal: charged } : {}),
            },
          ],
        },
      };
      mockFetch
        .mockResolvedValueOnce(jsonResponse(job))
        .mockResolvedValueOnce(new Response(chunkBytes, { status: 200 }));

      const client = new SIEClient("http://gw:8080");
      const results = await client.jobs.results("job-1");
      expect(results.settled_credits).toBe(5);
      expect(results.settled_credits_decimal).toBe(settled);
      expect(results.chunks[0].credits_charged).toBe(5);
      expect(results.chunks[0].credits_charged_decimal).toBe(charged ?? null);
    }
  });

  it("results refreshes the job after a replica miss and discards partial items", async () => {
    const chunk = (id: string) =>
      packMessage([
        {
          success: true,
          id,
          units: { input_tokens: 5 },
          result_msgpack: packMessage({ dense: { dims: 2, values: [0.1, 0.2] } }),
        },
      ]);
    const job = (prefix: string) => ({
      id: "job-1",
      state: "succeeded",
      total_items: 2,
      output: {
        kind: "refs",
        chunks: [
          { seq: 0, items: 1, state: "succeeded", ref: `http://refs.local/${prefix}-0` },
          { seq: 1, items: 1, state: "succeeded", ref: `http://refs.local/${prefix}-1` },
        ],
      },
    });
    mockFetch
      .mockResolvedValueOnce(jsonResponse(job("stale")))
      .mockResolvedValueOnce(new Response(chunk("discarded"), { status: 200 }))
      .mockResolvedValueOnce(
        jsonResponse({ detail: { code: "RESULT_NOT_FOUND", message: "not on this replica" } }, 404),
      )
      .mockResolvedValueOnce(jsonResponse(job("fresh")))
      .mockResolvedValueOnce(new Response(chunk("0"), { status: 200 }))
      .mockResolvedValueOnce(new Response(chunk("1"), { status: 200 }));

    const client = new SIEClient("http://gw:8080");
    const results = await client.jobs.results("job-1");

    expect(mockFetch).toHaveBeenCalledTimes(6);
    expect(results.retrieved).toBe(2);
    expect(results.items.map((item) => item.id)).toEqual(["0", "1"]);
    expect(results.chunks.map((chunk) => chunk.ref)).toEqual([
      "http://refs.local/fresh-0",
      "http://refs.local/fresh-1",
    ]);
  });

  it("results bounds replica-miss refreshes", async () => {
    const job = {
      id: "job-1",
      state: "succeeded",
      output: {
        kind: "refs",
        chunks: [{ seq: 0, items: 1, state: "succeeded", ref: "http://refs.local/stale" }],
      },
    };
    const expectedAttempts = 4;
    for (let attempt = 0; attempt < expectedAttempts; attempt += 1) {
      mockFetch
        .mockResolvedValueOnce(jsonResponse(job))
        .mockResolvedValueOnce(
          jsonResponse(
            { detail: { code: "RESULT_NOT_FOUND", message: "not on this replica" } },
            404,
          ),
        );
    }

    const client = new SIEClient("http://gw:8080");
    await expect(client.jobs.results("job-1")).rejects.toMatchObject({
      code: "RESULT_NOT_FOUND",
      statusCode: 404,
    });
    expect(mockFetch).toHaveBeenCalledTimes(expectedAttempts * 2);
  });

  it.each([
    [404, "NOT_FOUND"],
    [503, "STORAGE_UNAVAILABLE"],
  ])("results does not refresh unrelated ref failure %i %s", async (status, code) => {
    const job = {
      id: "job-1",
      state: "succeeded",
      output: {
        kind: "refs",
        chunks: [{ seq: 0, items: 1, state: "succeeded", ref: "http://refs.local/ref" }],
      },
    };
    mockFetch
      .mockResolvedValueOnce(jsonResponse(job))
      .mockResolvedValueOnce(
        jsonResponse({ detail: { code, message: "terminal ref failure" } }, status),
      );

    const client = new SIEClient("http://gw:8080");
    await expect(client.jobs.results("job-1")).rejects.toMatchObject({ code, statusCode: status });
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });

  it("wait polls until the job reaches a terminal state", async () => {
    mockFetch
      .mockResolvedValueOnce(jsonResponse({ id: "job-1", state: "running" }))
      .mockResolvedValueOnce(jsonResponse({ id: "job-1", state: "succeeded" }));
    const client = new SIEClient("http://gw:8080");
    const job = await client.jobs.wait("job-1", { pollMs: 0 });
    expect(job.state).toBe("succeeded");
    expect(mockFetch.mock.calls.length).toBe(2);
  });

  it.each([429, 502, 503, 504])("wait retries a transient %i poll failure", async (status) => {
    mockFetch
      .mockResolvedValueOnce(jsonResponse({ error: { code: "BUSY", message: "busy" } }, status))
      .mockResolvedValueOnce(jsonResponse({ id: "job-1", state: "succeeded" }));
    const client = new SIEClient("http://gw:8080");
    const job = await client.jobs.wait("job-1", { pollMs: 0 });
    expect(job.state).toBe("succeeded");
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });

  it("wait retries a lost poll connection", async () => {
    const cause = Object.assign(new Error("reset"), { code: "ECONNRESET" });
    mockFetch
      .mockRejectedValueOnce(new TypeError("fetch failed", { cause }))
      .mockResolvedValueOnce(jsonResponse({ id: "job-1", state: "succeeded" }));
    const client = new SIEClient("http://gw:8080");
    const job = await client.jobs.wait("job-1", { pollMs: 0 });
    expect(job.state).toBe("succeeded");
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });

  it.each([400, 500])("wait does not retry a terminal %i poll failure", async (status) => {
    mockFetch.mockResolvedValueOnce(
      jsonResponse({ error: { code: "BROKEN", message: "broken" } }, status),
    );
    const client = new SIEClient("http://gw:8080");
    await expect(client.jobs.wait("job-1", { pollMs: 0 })).rejects.toMatchObject({
      statusCode: status,
    });
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });

  it("wait does not retry a transient poll failure the server vetoes", async () => {
    mockFetch
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ error: { code: "BUSY", message: "busy" } }), {
          status: 503,
          headers: {
            "Content-Type": "application/json",
            "Retry-After": "0",
            "X-Should-Retry": "false",
          },
        }),
      )
      .mockResolvedValueOnce(jsonResponse({ id: "job-1", state: "succeeded" }));
    const client = new SIEClient("http://gw:8080");
    await expect(client.jobs.wait("job-1", { pollMs: 0 })).rejects.toMatchObject({
      statusCode: 503,
    });
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });

  it("wait bounds a retried poll by its deadline", async () => {
    vi.useFakeTimers();
    try {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({ error: { code: "BUSY", message: "busy" } }, 503),
      );
      let capturedInit: RequestInit | undefined;
      mockFetch.mockImplementationOnce((_url: string, init: RequestInit) => {
        capturedInit = init;
        return new Promise<Response>((_resolve, reject) => {
          init.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        });
      });
      const client = new SIEClient("http://gw:8080", { timeoutMs: 2_000 });
      const waiting = client.jobs.wait("job-1", { timeoutMs: 100, pollMs: 1 });
      waiting.catch(() => {});

      await vi.advanceTimersByTimeAsync(1);
      expect(mockFetch).toHaveBeenCalledTimes(2);
      expect(capturedInit?.signal?.aborted).toBe(false);
      await vi.advanceTimersByTimeAsync(98);
      expect(capturedInit?.signal?.aborted).toBe(false);
      await vi.advanceTimersByTimeAsync(1);
      expect(capturedInit?.signal?.aborted).toBe(true);
      await expect(waiting).rejects.toMatchObject({ code: "job_wait_timeout" });
    } finally {
      vi.useRealTimers();
    }
  });

  it("wait throws a job_wait_timeout RequestError when the deadline passes", async () => {
    mockFetch.mockResolvedValue(jsonResponse({ id: "job-1", state: "running" }));
    const client = new SIEClient("http://gw:8080");
    await expect(client.jobs.wait("job-1", { timeoutMs: 0, pollMs: 0 })).rejects.toMatchObject({
      code: "job_wait_timeout",
    });
  });

  it("submit floors the abort timeout to 120s (survives a 30s client timeout)", () => {
    vi.useFakeTimers();
    try {
      let capturedInit: RequestInit | undefined;
      mockFetch.mockImplementationOnce((_url: string, init: RequestInit) => {
        capturedInit = init;
        return new Promise<Response>(() => {}); // never settles; we only inspect the signal
      });
      const client = new SIEClient("http://gw:8080", { timeoutMs: 30_000 });
      client.jobs.submit({ source: ["a"], model: "m" }).catch(() => {}); // swallow the eventual abort
      expect(capturedInit?.signal?.aborted).toBe(false);
      vi.advanceTimersByTime(30_000);
      expect(capturedInit?.signal?.aborted).toBe(false); // past the 30s client timeout, still alive
      vi.advanceTimersByTime(90_001);
      expect(capturedInit?.signal?.aborted).toBe(true); // aborts at the 120s floor
    } finally {
      vi.useRealTimers();
    }
  });
});
