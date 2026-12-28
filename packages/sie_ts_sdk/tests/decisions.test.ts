/** SIEClient.decisions: the OpenAI-compatible `POST /v1/decisions`. */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { SIEClient } from "../src/client.js";
import { ServerError } from "../src/errors.js";

const mockFetch = vi.fn();
vi.stubGlobal("fetch", mockFetch);

// biome-ignore lint/suspicious/noExplicitAny: golden fixture JSON
const FIXTURE: any = JSON.parse(
  readFileSync(
    fileURLToPath(new URL("../../wire-fixtures/decisions.json", import.meta.url)),
    "utf8",
  ),
);
// biome-ignore lint/suspicious/noExplicitAny: golden fixture JSON
const ANSWERED: any[] = [...FIXTURE.requests, ...FIXTURE.fixed_requests].filter(
  (entry) => entry.response !== undefined,
);
const MODEL = "acme/policy-classifier";
const ONE_ANSWER = {
  model: MODEL,
  answers: [{ type: "predicate", name: "spam", probability: 0.95 }],
  usage: {},
};
const TWO_INPUTS = { model: MODEL, inputs: [{ input: "a" }, { input: "b" }] };

function reply(status: number, body: unknown, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

function sentBody(call = 0): unknown {
  return JSON.parse(mockFetch.mock.calls[call]?.[1].body);
}

describe("SIEClient.decisions", () => {
  let client: SIEClient;

  beforeEach(() => {
    mockFetch.mockReset();
    client = new SIEClient("http://localhost:8080");
  });

  it.each(ANSWERED.map((entry) => [entry.name, entry] as const))(
    "passes the wire request and response through unchanged: %s",
    async (_name, entry) => {
      mockFetch.mockResolvedValueOnce(reply(200, entry.response));
      const result = await client.decisions(entry.request);
      expect(mockFetch.mock.calls[0]?.[0]).toBe("http://localhost:8080/v1/decisions");
      expect(sentBody()).toEqual(entry.request);
      expect(result).toEqual(entry.response);
    },
  );

  it("returns an input the model could not read as a typed entry", async () => {
    const refused = { error: { message: "too long", code: "INPUT_TOO_LONG" } };
    mockFetch.mockResolvedValueOnce(
      reply(200, { model: MODEL, results: [{ answers: [] }, refused], usage: {} }),
    );
    const result = await client.decisions(TWO_INPUTS);
    expect(result.results[1]?.error?.code).toBe("INPUT_TOO_LONG");
  });

  it("sends and checks the inputs it was given, also when the caller changes its list", async () => {
    const answered = { model: MODEL, results: [{ answers: [] }, { answers: [] }], usage: {} };
    const inputs = [{ input: "a" }, { input: "b" }];
    mockFetch.mockImplementationOnce(async () => {
      inputs.pop();
      return reply(429, {}, { "Retry-After": "0" });
    });
    mockFetch.mockResolvedValueOnce(reply(200, answered));
    expect(await client.decisions({ model: MODEL, inputs })).toEqual(answered);
    expect(sentBody(1)).toEqual(TWO_INPUTS);
  });

  it.each(["LORA_LOADING", "MODEL_LOADING", "PROVISIONING", "RESOURCE_EXHAUSTED"])(
    "sends the request again after 503 %s",
    async (code) => {
      vi.useFakeTimers();
      try {
        mockFetch
          .mockResolvedValueOnce(
            reply(503, { error: { code, message: "wait" } }, { "Retry-After": "1" }),
          )
          .mockResolvedValueOnce(reply(200, ONE_ANSWER));
        const pending = client.decisions(
          { model: MODEL, input: "hi", lora_adapter: "policy-v2" },
          { waitForCapacity: true },
        );
        await vi.runAllTimersAsync();
        expect((await pending).answers).toEqual(ONE_ANSWER.answers);
        expect(mockFetch).toHaveBeenCalledTimes(2);
        expect(sentBody(1)).toEqual(sentBody(0));
      } finally {
        vi.useRealTimers();
      }
    },
  );

  it("raises a version conflict with its code", async () => {
    mockFetch.mockResolvedValueOnce(
      reply(
        503,
        { error: { code: "MODEL_VERSION_CONFLICT", message: "rollout in progress" } },
        { "Retry-After": "1" },
      ),
    );
    const error = await client.decisions(TWO_INPUTS).catch((e) => e);
    expect(error).toBeInstanceOf(ServerError);
    expect(error.code).toBe("MODEL_VERSION_CONFLICT");
  });

  it("sends a null LoRA selection and omits an absent one", async () => {
    mockFetch.mockImplementation(async () => reply(200, ONE_ANSWER));
    await client.decisions({ model: MODEL, input: "hi", lora_adapter: null });
    await client.decisions({ model: MODEL, input: "hi" });
    expect(sentBody(0)).toEqual({ model: MODEL, input: "hi", lora_adapter: null });
    expect(sentBody(1)).toEqual({ model: MODEL, input: "hi" });
  });

  it("needs exactly one of input and inputs", async () => {
    // @ts-expect-error a request with neither does not type-check
    await expect(client.decisions({ model: MODEL })).rejects.toThrow("exactly one of");
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it.each([
    [{ model: MODEL }, "no results list"],
    [{ model: MODEL, results: [{ answers: [] }] }, "1 results for 2 inputs"],
    [{ model: MODEL, results: [{ answers: [] }, {}] }, "neither answers nor an error"],
  ])("refuses a batch reply that does not match the inputs: %j", async (body, problem) => {
    mockFetch.mockResolvedValueOnce(reply(200, body));
    await expect(client.decisions(TWO_INPUTS)).rejects.toThrow(problem);
  });

  it("keeps the request id on a reply it refuses", async () => {
    const refused = reply(200, { model: MODEL });
    refused.headers.set("x-sie-request-id", "req-7");
    mockFetch.mockResolvedValueOnce(refused);
    await expect(client.decisions(TWO_INPUTS)).rejects.toMatchObject({
      code: "INVALID_RESPONSE",
      requestId: "req-7",
      request: { id: "req-7" },
    });
  });

  it("refuses a single reply without answers", async () => {
    mockFetch.mockResolvedValueOnce(reply(200, { model: MODEL, results: [] }));
    await expect(client.decisions({ model: MODEL, input: "hi" })).rejects.toThrow(
      "no answers list",
    );
  });
});
