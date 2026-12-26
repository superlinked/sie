import { describe, expect, it } from "vitest";
import {
  type CascadeRequest,
  type DecisionAnswer,
  type DecisionInputResult,
  RequestError,
  type SIEClient,
  cascadeDecisions,
} from "../src/index.js";

type Score = number | "refusal" | "not_applicable";
type Calls = Array<Record<string, unknown>>;

const QUESTIONS: CascadeRequest["questions"] = {
  spam: { band: [0.2, 0.8], instructions: "Is it advertising?" },
  abuse: { band: [0.4, 0.6], instructions: "Is it an insult?" },
  length: {},
};

/** Both models: the first scores by `scores[text]`, the second says 0.99 and counts 10 tokens per call. */
function fakeClient(scores: Record<string, Score[] | string>, second: Record<string, Error> = {}) {
  const calls: Calls = [];
  const score = (text: string, names: string[]): DecisionInputResult => {
    const row = scores[text];
    if (typeof row === "string") return { error: { code: row, message: "cannot read it" } };
    const answers = names.map((name, i): DecisionAnswer => {
      const value = row?.[i] ?? 0;
      return typeof value === "string"
        ? { type: value, name }
        : { type: "predicate", name, probability: value };
    });
    return { answers };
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
    const failure = second[req.input ?? ""];
    if (failure !== undefined) throw failure;
    const answers = names.map((name) => ({ type: "predicate", name, probability: 0.99 }));
    return { model: req.model, answers, usage: { input_tokens: 10 } };
  };
  return { calls, client: { decisions } as unknown as Pick<SIEClient, "decisions"> };
}

function run(
  scores: Record<string, Score[] | string>,
  { second, ...request }: Partial<CascadeRequest> & { second?: Record<string, Error> } = {},
) {
  const { calls, client } = fakeClient(scores, second);
  const outcome = cascadeDecisions(client, {
    inputs: Object.keys(scores).map((input) => ({ input })),
    questions: QUESTIONS,
    firstModel: "acme/policy",
    secondModel: "acme/reader",
    ...request,
  });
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
