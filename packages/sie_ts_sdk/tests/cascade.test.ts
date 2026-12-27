import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import * as errors from "../src/errors.js";
import {
  type CascadeOptions,
  type CascadeRequest,
  type DecisionAnswer,
  type DecisionInputResult,
  InputTooLongError,
  RequestError,
  type SIEClient,
  SIEConnectionError,
  type SecondLook,
  ServerError,
  cascadeDecisions,
  fitSecondLook,
} from "../src/index.js";

type Score = number | "refusal" | "not_applicable";
type Calls = Array<Record<string, unknown>>;

const QUESTIONS: CascadeRequest["questions"] = {
  spam: { band: [0.2, 0.8], instructions: "Is it advertising?" },
  abuse: { band: [0.4, 0.6], instructions: "Is it an insult?" },
  length: {},
};

/** Both models: the first scores by `scores[text]`, the second by `second[text]`, else 0.99, at 10 tokens. */
function fakeClient(
  scores: Record<string, Score[] | string>,
  second: Record<string, Score | Error | object> = {},
) {
  const calls: Calls = [];
  const answer = (name: string, said: Score): DecisionAnswer =>
    typeof said === "string"
      ? { type: said, name }
      : { type: "predicate", name, probability: said };
  const score = (text: string, names: string[]): DecisionInputResult => {
    const row = scores[text];
    if (typeof row === "string") return { error: { code: row, message: "cannot read it" } };
    return { answers: names.map((name, i) => answer(name, row?.[i] ?? 0)) };
  };
  const decisions = async (
    req: {
      model: string;
      input?: string;
      inputs?: Array<{ input: string }>;
      questions: Array<{ name: string }>;
    },
    options: unknown,
  ) => {
    calls.push({ ...req, options });
    const names = req.questions.map((question) => question.name);
    if (req.inputs !== undefined) {
      const results = req.inputs.map((entry) => score(entry.input, names));
      return { model: req.model, version: "v7", results, usage: { input_tokens: results.length } };
    }
    const said = second[req.input ?? ""] ?? 0.99;
    if (said instanceof Error) throw said;
    if (typeof said === "object") return said;
    const answers = names.map((name) => answer(name, said));
    return { model: req.model, answers, usage: { input_tokens: 10 } };
  };
  return { calls, client: { decisions } as unknown as Pick<SIEClient, "decisions"> };
}

function run(
  scores: Record<string, Score[] | string>,
  {
    second,
    ...request
  }: Partial<CascadeRequest> & { second?: Record<string, Score | Error | object> } = {},
  options?: CascadeOptions,
) {
  const { calls, client } = fakeClient(scores, second);
  const outcome = cascadeDecisions(
    client,
    {
      inputs: Object.keys(scores).map((input) => ({ input })),
      questions: QUESTIONS,
      firstModel: "acme/policy",
      secondModel: "acme/reader",
      ...request,
    },
    options,
  );
  return { outcome, calls };
}

describe("cascadeDecisions", () => {
  it("asks about the inputs it was given, also when the caller changes its request", async () => {
    const inputs = [{ input: "unsure" }];
    const questions = { ...QUESTIONS };
    const { outcome, calls } = run({ unsure: [0.5, 0.1, 0.5] }, { inputs, questions });
    inputs.length = 0;
    questions.spam = {};
    await outcome;
    expect(calls[1]).toMatchObject({
      input: "unsure",
      questions: [{ name: "spam", instructions: "Is it advertising?" }],
    });
  });

  it("sends only uncertain questions to the second model", async () => {
    const { outcome, calls } = run({
      sure: [0.95, 0.1, 0.5],
      one: [0.5, 0.1, 0.5],
      both: [0.2, 0.6, 0.5],
    });
    const { results, first, second } = await outcome;
    expect(results.map((result) => [...result.values()].map((answer) => answer.stage))).toEqual([
      ["first", "first", "first"],
      ["second", "first", "first"],
      ["second", "second", "first"],
    ]);
    expect(results[1]?.get("spam")).toEqual({
      stage: "second",
      answer: { type: "predicate", name: "spam", probability: 0.99 },
      firstProbability: 0.5,
    });
    expect(calls[1]).toMatchObject({
      input: "one",
      questions: [{ type: "predicate", name: "spam", instructions: "Is it advertising?" }],
    });
    expect(first).toEqual({ calls: 1, inputs: 3, inputTokens: 3, versions: ["v7"] });
    expect(second).toEqual({ calls: 2, inputs: 2, inputTokens: 20, versions: [] });
  });

  it("sends an input too long for the first model to the second", async () => {
    const [result] = (await run({ long: "INPUT_TOO_LONG" }).outcome).results;
    expect(result?.get("spam")?.stage).toBe("second");
    // A question without instructions cannot be asked of the second model.
    expect(result?.get("length")).toEqual({
      stage: "none",
      error: { code: "INPUT_TOO_LONG", message: "cannot read it" },
    });
  });

  it("does not score an input the first model cannot read for another reason", async () => {
    const { outcome, calls } = run({ bad: "INVALID_INPUT" });
    const [result] = (await outcome).results;
    expect([...(result?.values() ?? [])].every((answer) => answer.stage === "none")).toBe(true);
    expect(calls).toHaveLength(1);
  });

  it("escalates a refusal and keeps a label that does not apply", async () => {
    const [result] = (await run({ text: ["refusal", "not_applicable", 0.5] }).outcome).results;
    expect(result?.get("spam")?.stage).toBe("second");
    expect(result?.get("abuse")).toEqual({
      stage: "first",
      answer: { type: "not_applicable", name: "abuse" },
    });
  });

  it("does not score an uncertain input the second model finds too long", async () => {
    const second = { text: new RequestError("too long", "INPUT_TOO_LONG", 400) };
    const result = await run({ text: [0.5, 0.1, 0.5] }, { second }).outcome;
    expect(result.results[0]?.get("spam")).toEqual({
      stage: "none",
      error: { code: "INPUT_TOO_LONG", message: "too long" },
      firstProbability: 0.5,
    });
    expect(result.second.calls).toBe(1);
  });

  it("rejects on any other failure and starts no further call", async () => {
    const texts = Array.from({ length: 20 }, (_, i) => `t${i}`);
    const { outcome, calls } = run(Object.fromEntries(texts.map((text) => [text, [0.5, 0, 0]])), {
      second: { t0: new RequestError("no", "INVALID_INPUT", 400) },
    });
    await expect(outcome).rejects.toThrow("no");
    expect(calls.length).toBeLessThan(20);
  });

  it("splits inputs beyond one request and keeps their order", async () => {
    const inputs = Array.from({ length: 1000 }, (_, i) => ({ input: `t${i}` }));
    const scores = Object.fromEntries(
      inputs.map(({ input }, i) => [input, [i === 600 ? 0.5 : 0.9, 0.1, 0.5]]),
    );
    const { outcome, calls } = run(scores, { inputs });
    const { results } = await outcome;
    const sizes = calls.flatMap((call) => (Array.isArray(call.inputs) ? [call.inputs.length] : []));
    expect(sizes).toEqual([512, 488]);
    expect(results.findIndex((result) => result.get("spam")?.stage === "second")).toBe(600);
  });

  it("passes each stage its LoRA and leaves an unset one out", async () => {
    const { outcome, calls } = run({ text: [0.5, 0.1, 0.5] }, { secondLoraAdapter: null });
    await outcome;
    expect(calls[0]).not.toHaveProperty("lora_adapter");
    expect(calls[1]).toHaveProperty("lora_adapter", null);
  });

  it.each([
    [{}, "at least one question"],
    [{ spam: { band: [0.8, 0.2], instructions: "x" } }, "low <= high"],
    [{ spam: { band: [0.2, 1.2], instructions: "x" } }, "low <= high"],
    [{ spam: { band: [0.2, 0.8] } }, "needs instructions"],
  ] as Array<[CascadeRequest["questions"], string]>)(
    "refuses a malformed question before any call: %j",
    async (questions, message) => {
      const { outcome, calls } = run({ text: [0.5] }, { questions });
      await expect(outcome).rejects.toThrow(message);
      expect(calls).toHaveLength(0);
    },
  );
});

/** The cases that the Python SDK runs too, with their field names in this SDK's spelling. */
type Named = { name: string };
type SharedError = { error: string; code?: string; message: string };
type SharedFit = { first: number[]; second: number[]; readShare: number; flagShare: number };
interface Shared {
  fit: Array<SharedFit & SecondLook & Named>;
  fitRefused: Array<SharedFit & { match: string }>;
  cascade: Array<
    Named & {
      questions: CascadeRequest["questions"];
      onSecondError?: CascadeOptions["onSecondError"];
      inputs: Record<string, { first: Score[] | string; second?: Score | SharedError }>;
      calls: Array<[string, string[]]>;
      results: Record<string, Record<string, Record<string, unknown>>>;
    }
  >;
  questionsRefused: Array<{ question: CascadeRequest["questions"][string]; match: string }>;
}

const camel = (_key: string, value: unknown): unknown =>
  value !== null && typeof value === "object" && !Array.isArray(value)
    ? Object.fromEntries(
        Object.entries(value).map(([key, inner]) => [
          key.replace(/_([a-z])/g, (_, letter: string) => letter.toUpperCase()),
          inner,
        ]),
      )
    : value;
const SHARED: Shared = JSON.parse(
  readFileSync(
    fileURLToPath(new URL("../../wire-fixtures/cascade.json", import.meta.url)),
    "utf-8",
  ),
  camel,
);
// The messages name the options as each language spells them.
const spelled = (match: string) => match.replace(/_([a-z])/g, (_, c: string) => c.toUpperCase());

function failure(said: Score | SharedError): Score | Error {
  if (typeof said !== "object") return said;
  if (said.error === "ServerError") return new ServerError(said.message, said.code, 500);
  if (said.error === "InputTooLongError") return new InputTooLongError(said.message);
  return new SIEConnectionError(said.message);
}

describe("second look", () => {
  it.each(SHARED.cascade)("$name", async ({ questions, onSecondError, inputs, ...expected }) => {
    const { outcome, calls } = run(
      Object.fromEntries(Object.entries(inputs).map(([text, { first }]) => [text, first])),
      {
        questions,
        second: Object.fromEntries(
          Object.entries(inputs).flatMap(([text, { second }]) =>
            second === undefined ? [] : [[text, failure(second)]],
          ),
        ),
      },
      onSecondError && { onSecondError },
    );
    const { results, second } = await outcome;
    const found = Object.keys(inputs).map((text, i) => [
      text,
      Object.fromEntries(
        [...(results[i] ?? [])].map(([name, { answer, score, ...rest }]) => [
          name,
          {
            ...rest,
            ...(answer && { answer: "probability" in answer ? answer.probability : answer.type }),
            ...(score !== undefined && { score: Number(score.toFixed(8)) }),
          },
        ]),
      ),
    ]);
    expect(Object.fromEntries(found)).toEqual(expected.results);
    const seconds = calls
      .filter((call) => call.model === "acme/reader")
      .map((call) => [call.input, (call.questions as Named[]).map(({ name }) => name)]);
    expect(seconds).toHaveLength(expected.calls.length);
    expect(seconds).toEqual(expect.arrayContaining(expected.calls));
    expect(second.calls).toBe(expected.calls.length);
    expect(second.inputs).toBe(new Set(expected.calls.map(([text]) => text)).size);
  });

  it.each(SHARED.questionsRefused)(
    "refuses a malformed combine before any call: $match",
    async ({ question, match }) => {
      const { outcome, calls } = run({ text: [0.5] }, { questions: { threat: question } });
      await expect(outcome).rejects.toThrow(RangeError);
      await expect(outcome).rejects.toThrow(match);
      expect(calls).toEqual([]);
    },
  );

  it.each(SHARED.fit)("fits limits: $name", ({ first, second, readShare, flagShare, ...look }) => {
    const { band, combine } = fitSecondLook(first, second, { readShare, flagShare });
    expect(band).toEqual(look.band);
    expect(Object.keys(combine).sort()).toEqual(Object.keys(look.combine).sort());
    for (const [key, value] of Object.entries(look.combine)) {
      expect(combine[key as keyof typeof combine]).toBeCloseTo(value, 6);
    }
  });

  it.each(SHARED.fitRefused)(
    "refuses to fit what gives no limits: $match",
    ({ first, second, match, ...shares }) => {
      expect(() => fitSecondLook(first, second, shares)).toThrow(RangeError);
      expect(() => fitSecondLook(first, second, shares)).toThrow(spelled(match));
    },
  );

  it("keeps the fitted shares on the inputs they were fitted on", async () => {
    const texts = Array.from({ length: 200 }, (_, i) => `text ${i}`);
    const first = texts.map((_, i) => (((i * 37) % 200) + 0.5) / 200);
    const second = texts.map((_, i) => (((i * 83 + 11) % 200) + 0.5) / 200);
    const look = fitSecondLook(first, second, { readShare: 0.1, flagShare: 0.05 });
    const { outcome } = run(Object.fromEntries(texts.map((text, i) => [text, [first[i] ?? 0]])), {
      questions: { threat: { instructions: "Is it a threat?", ...look } },
      second: Object.fromEntries(texts.map((text, i) => [text, second[i] ?? 0])),
    });
    const { results, second: stage } = await outcome;
    expect(stage.inputs).toBe(20);
    expect(results.filter((result) => result.get("threat")?.flagged)).toHaveLength(10);
  });

  it("lets the second stage have its own client and options", async () => {
    const other = fakeClient({}, { text: 0.7 });
    const secondOptions = { waitForCapacity: false };
    const { outcome, calls } = run(
      { text: [0.5] },
      { questions: { spam: QUESTIONS.spam ?? {} } },
      {
        gpu: "l4",
        waitForCapacity: true,
        secondClient: other.client,
        secondOptions,
      },
    );
    secondOptions.waitForCapacity = true; // The caller can change its own options between the calls.
    const { results } = await outcome;
    expect(results[0]?.get("spam")?.answer).toMatchObject({ probability: 0.7 });
    expect(calls.map(({ model, options }) => [model, options])).toEqual([
      ["acme/policy", { gpu: "l4", waitForCapacity: true }],
    ]);
    expect(other.calls.map(({ model, options }) => [model, options])).toEqual([
      ["acme/reader", { gpu: "l4", waitForCapacity: false }],
    ]);
  });

  it.each([
    {
      name: "no answers",
      said: { answers: [], usage: { input_tokens: 1 } },
      code: "INVALID_RESPONSE",
    },
    {
      name: "no usage",
      said: { answers: [{ type: "predicate", name: "spam", probability: 0.9 }] },
      code: "INVALID_RESPONSE",
    },
    {
      name: "an empty answer",
      said: { answers: [{}], usage: { input_tokens: 1 } },
      code: "INVALID_RESPONSE",
    },
    {
      name: "a null probability",
      said: { answers: [{ type: "predicate", probability: null }], usage: { input_tokens: 1 } },
      code: "INVALID_RESPONSE",
    },
    {
      name: "a null usage",
      said: { answers: [{ type: "refusal" }], usage: { input_tokens: null } },
      code: "INVALID_RESPONSE",
    },
    {
      name: "a null answer",
      said: { answers: [null], usage: { input_tokens: 1 } },
      code: "INVALID_RESPONSE",
    },
    {
      name: "a probability as text",
      said: { answers: [{ type: "predicate", probability: "0.9" }], usage: { input_tokens: 1 } },
      code: "INVALID_RESPONSE",
    },
    {
      name: "a probability of -1e999, which JSON allows",
      said: JSON.parse(
        '{"answers":[{"type":"predicate","probability":-1e999}],"usage":{"input_tokens":1}}',
      ),
      code: "INVALID_RESPONSE",
    },
    {
      name: "two answers to one question",
      said: { answers: [{ type: "refusal" }, { type: "refusal" }], usage: { input_tokens: 1 } },
      code: "INVALID_RESPONSE",
    },
    {
      name: "a number for the usage",
      said: { answers: [{ type: "refusal" }], usage: 5 },
      code: "INVALID_RESPONSE",
    },
    {
      name: "an error of the package's other build",
      said: Object.assign(new Error("lost"), { name: "SIEConnectionError" }),
      code: "SIEConnectionError",
    },
    {
      name: "a lost connection",
      said: new SIEConnectionError("connection reset", "other"),
      code: "SIEConnectionError",
    },
  ])("keeps or throws any failure of the second call: $name", async ({ said, code }) => {
    const second = { text: said };
    const kept = await run({ text: [0.5, 0.1, 0.5] }, { second }, { onSecondError: "first" })
      .outcome;
    expect(kept.results[0]?.get("spam")).toMatchObject({ stage: "first", secondError: { code } });
    await expect(run({ text: [0.5, 0.1, 0.5] }, { second }).outcome).rejects.toThrow();
  });

  it.each(Object.entries(errors))("keeps a %s of the other build", async (name, ErrorClass) => {
    const real = new (ErrorClass as new (...args: unknown[]) => Error)("lost", {}, 500);
    expect(real.name).toBe(name);
    const said = Object.assign(new Error("lost"), { name, statusCode: 500 });
    const { outcome } = run(
      { text: [0.5, 0.1, 0.5] },
      { second: { text: said } },
      { onSecondError: "first" },
    );
    const { results } = await outcome;
    expect(results[0]?.get("spam")).toMatchObject({ stage: "first", secondError: { code: name } });
  });

  it.each([
    { name: "a mistake in the call", thrown: new TypeError("not a function") },
    { name: "the caller's own abort", thrown: new DOMException("stopped", "AbortError") },
    { name: "an error of the caller's own client", thrown: new Error("no configuration") },
    {
      name: "a request refused before it was sent",
      thrown: new RequestError("no", "INVALID_INPUT"),
    },
  ])("throws $name also with onSecondError first", async ({ thrown }) => {
    const { outcome } = run(
      { text: [0.5, 0.1, 0.5] },
      { second: { text: thrown } },
      { onSecondError: "first" },
    );
    await expect(outcome).rejects.toThrow(thrown.message);
  });

  it.each([
    { onSecondError: "throw", field: "error" },
    { onSecondError: "first", field: "secondError" },
  ] as const)("gives two results no shared $field", async ({ onSecondError, field }) => {
    const second = { text: new InputTooLongError("too long") };
    const { results } = await run({ text: [0.5, 0.5, 0.5] }, { second }, { onSecondError }).outcome;
    const [spam, abuse] = ["spam", "abuse"].map((name) => results[0]?.get(name)?.[field]);
    expect(spam).toEqual(abuse);
    expect(spam).not.toBe(abuse);
  });

  it("takes a combine of null for none, as in JSON", async () => {
    const question = { ...QUESTIONS.spam, combine: null as never };
    const { outcome } = run({ text: [0.5] }, { questions: { spam: question } });
    expect((await outcome).results[0]?.get("spam")).not.toHaveProperty("flagged");
  });

  it("refuses a missing probability", () => {
    const scores = [0.1, 0.2, 0.3, null as unknown as number];
    expect(() => fitSecondLook(scores, scores, { readShare: 0.5, flagShare: 0.25 })).toThrow(
      "every probability",
    );
  });

  it("does not round a share of whole inputs down", () => {
    const scores = Array.from({ length: 100 }, (_, i) => (i + 0.5) / 100);
    const { band, combine } = fitSecondLook(scores, scores, { readShare: 0.57, flagShare: 0.29 });
    expect(scores.filter((score) => score >= band[0])).toHaveLength(57);
    expect(scores.filter((score) => score > combine.firstLimit)).toHaveLength(29);
  });

  it("refuses an unknown choice for second errors before any call", async () => {
    const { outcome, calls } = run({ text: [0.5] }, {}, {
      onSecondError: "ignore",
    } as unknown as CascadeOptions);
    await expect(outcome).rejects.toThrow("onSecondError");
    expect(calls).toEqual([]);
  });
});
