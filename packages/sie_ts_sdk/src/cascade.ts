/**
 * Two-stage decisions: a cheap model scores every input, a slower one reads only
 * the uncertain ones. Both stages are `POST /v1/decisions` calls, so nothing is
 * configured on the server. Mirrors the Python SDK's `sie_sdk.cascade`.
 *
 * The second answer replaces the first. To add the two scores instead, fit
 * limits on earlier inputs with `fitSecondLook` and put them into the question.
 */

import type { SIEClient } from "./client.js";
import type {
  DecisionAnswer,
  DecisionInput,
  DecisionOptions,
  DecisionResult,
  PredicateQuestion,
} from "./decisions.js";
import * as errors from "./errors.js";
import { RequestError, SIEError } from "./errors.js";

// Limits of one /v1/decisions request.
const MAX_INPUTS = 512;
const MAX_ANSWERS = 16_384;
const TOO_LONG = "INPUT_TOO_LONG";
// A probability this close to 0 or 1 counts as this far from it, so that its log-odds are finite.
const MIN_PROBABILITY = 1e-12;

/**
 * How the two models' scores of one question become one verdict, from
 * `fitSecondLook`. The combined score is each model's log-odds divided by its
 * spread, added up. An input is flagged above `limit`. `firstLimit` and
 * `secondLimit` are probabilities, for an input that only one of the models
 * scored.
 */
export interface CombinedScore {
  firstSpread: number;
  secondSpread: number;
  limit: number;
  firstLimit: number;
  secondLimit: number;
}

/** The part of a `CascadeQuestion` that `fitSecondLook` sets. */
export interface SecondLook {
  band: [low: number, high: number];
  combine: CombinedScore;
}

export interface SecondLookShares {
  /** The share of the inputs that the second model reads, those with the highest first probability. */
  readShare: number;
  /**
   * The share of the inputs to flag, below `readShare`. Leave out the inputs
   * that break the policy, and this is the false-alarm rate. For a rare policy
   * it is close to that rate anyway.
   */
  flagShare: number;
}

/**
 * How one question of the first model is routed. A first-stage probability
 * inside `band` (both ends included) sends the input to the second model, which
 * reads `instructions`. So does an input the first model finds too long or
 * declines. Without `instructions` the question is only ever asked of the first
 * model.
 *
 * With `combine`, every scored answer says whether the input is `flagged`, by
 * both scores where there are two. The second model is then asked this question
 * in a request of its own, because some models' answers depend on the other
 * questions of a request.
 */
export interface CascadeQuestion {
  band?: [low: number, high: number];
  instructions?: string;
  combine?: CombinedScore;
}

interface ErrorText {
  message: string;
  code: string;
}

/**
 * The answer to one question about one input. `stage` is `"none"` when neither
 * model could answer. `firstProbability` is what the first model said of an
 * input that went to the second.
 *
 * `secondError` says why the second model's answer is missing, when
 * `onSecondError: "first"` let the first model's result stand. `flagged` and the
 * combined `score` belong to a question with `combine`: `flagged` is set when at
 * least one model gave a probability, also at stage `"none"`, and `score` when
 * both did.
 */
export type CascadeAnswer =
  | {
      stage: "first" | "second";
      answer: DecisionAnswer;
      error?: undefined;
      firstProbability?: number;
      secondError?: ErrorText;
      flagged?: boolean;
      score?: number;
    }
  | {
      stage: "none";
      error: ErrorText;
      answer?: undefined;
      firstProbability?: number;
      secondError?: ErrorText;
      flagged?: boolean;
      score?: undefined;
    };

/** What one stage cost. `versions` are those of the weights that answered, for a model that has them. */
export interface CascadeStage {
  calls: number;
  inputs: number;
  inputTokens: number;
  versions: string[];
}

export interface CascadeRequest {
  /** Any number of inputs. */
  inputs: DecisionInput[];
  /** The first model's questions by name. */
  questions: Record<string, CascadeQuestion>;
  /** A fixed-question decision model. */
  firstModel: string;
  /** A decision model that reads `instructions`. */
  secondModel: string;
  /** LoRA of the first model, as `lora_adapter` of `SIEClient.decisions`. */
  firstLoraAdapter?: string | null;
  /** LoRA of the second model. */
  secondLoraAdapter?: string | null;
}

export interface CascadeOptions extends DecisionOptions {
  /** Second-stage calls in flight at once (default 8). */
  maxConcurrency?: number;
  /**
   * The client of the second stage, for a second model on another server or
   * with time limits of its own (`timeoutMs` and `provisionTimeout`).
   */
  secondClient?: Pick<SIEClient, "decisions">;
  /** Options of the second-stage calls, over the ones for both stages. */
  secondOptions?: DecisionOptions;
  /**
   * What a failed second-stage call does. `"throw"` (the default) rejects,
   * except that an input too long for the second model gets no answer. `"first"`
   * keeps the first model's result and puts the reason into `secondError`. A
   * call that the client refuses before sending it rejects either way.
   */
  onSecondError?: "throw" | "first";
}

/** One map from question name to answer per input, in input order, and what each stage cost. */
export interface CascadeResult {
  results: Array<Map<string, CascadeAnswer>>;
  first: CascadeStage;
  second: CascadeStage;
}

function logOdds(probability: number): number {
  const p = Math.min(Math.max(probability, MIN_PROBABILITY), 1 - MIN_PROBABILITY);
  return Math.log(p) - Math.log(1 - p);
}

function spread(values: number[]): number {
  if (values.every((value) => value === values[0])) {
    throw new RangeError("a model gives every input the same probability");
  }
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  return Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length);
}

/**
 * Set the limits of one question from both models' probabilities for the same
 * earlier inputs, in the same order.
 *
 * No labels are needed. Collect the probabilities with one question in a call:
 * a model can score a question differently beside others, and a question with
 * `combine` is asked alone. The limits hold for these weights and for inputs
 * like these: fit them again when either changes. Use so many inputs that
 * `flagShare` of them is at least a few dozen.
 *
 * Returns `band` and `combine` of a `CascadeQuestion`. Throws `RangeError` when
 * the shares, the probabilities or their number cannot give limits.
 */
export function fitSecondLook(
  first: number[],
  second: number[],
  { readShare, flagShare }: SecondLookShares,
): SecondLook {
  if (!(0 < flagShare && flagShare < readShare && readShare < 1)) {
    throw new RangeError("the shares must be 0 < flagShare < readShare < 1");
  }
  if (first.length !== second.length) {
    throw new RangeError(`first has ${first.length} probabilities and second has ${second.length}`);
  }
  if (
    ![first, second].every((side) => side.every((p) => typeof p === "number" && 0 <= p && p <= 1))
  ) {
    throw new RangeError("every probability must be a number from 0 to 1");
  }
  // 0.29 * 100 is a little less than 29 in floating point.
  const read = Math.min(Math.floor(readShare * first.length + 1e-9), first.length - 1);
  const flag = Math.floor(flagShare * first.length + 1e-9);
  if (flag < 1) {
    throw new RangeError(`flagShare=${flagShare} of ${first.length} inputs is less than one input`);
  }
  const firstSpread = spread(first.map(logOdds));
  const secondSpread = spread(second.map(logOdds));
  // A score counts only above its limit, so a share is never exceeded, also when inputs have equal scores.
  const descending = (values: number[]) => [...values].sort((a, b) => b - a);
  const byFirst = descending(first);
  const readBySecond = byFirst.filter((p) => p > (byFirst[read] as number));
  if (readBySecond.length <= flag) {
    throw new RangeError(
      "too few inputs, or too many with equal first scores, to read more of them than are flagged",
    );
  }
  const low = readBySecond[readBySecond.length - 1] as number;
  const scores = first.flatMap((p, i) =>
    p >= low ? [combined(p, second[i] as number, { firstSpread, secondSpread })] : [],
  );
  return {
    band: [low, 1],
    combine: {
      firstSpread,
      secondSpread,
      limit: descending(scores)[flag] as number,
      firstLimit: byFirst[flag] as number,
      secondLimit: descending(second)[flag] as number,
    },
  };
}

function combined(
  first: number,
  second: number,
  { firstSpread, secondSpread }: Pick<CombinedScore, "firstSpread" | "secondSpread">,
): number {
  return logOdds(first) / firstSpread + logOdds(second) / secondSpread;
}

/** `flagged`, and `score` when both models scored the input, for a question with `combine`. */
function verdict(
  combine: CombinedScore | null | undefined,
  first: DecisionAnswer | undefined,
  second?: DecisionAnswer,
): { flagged?: boolean; score?: number } {
  if (!combine) return {};
  const a = first?.type === "predicate" ? first.probability : undefined;
  const b = second?.type === "predicate" ? second.probability : undefined;
  if (a !== undefined && b !== undefined) {
    const score = combined(a, b, combine);
    return { score, flagged: score > combine.limit };
  }
  if (a !== undefined) return { flagged: a > combine.firstLimit };
  if (b !== undefined) return { flagged: b > combine.secondLimit };
  return {};
}

function checkCombine(name: string, { band, combine }: CascadeQuestion): void {
  if (!combine) return;
  if (band === undefined) throw new RangeError(`"${name}" has combine, so it needs a band`);
  const { firstSpread, secondSpread, limit, firstLimit, secondLimit } = combine;
  if (![firstSpread, secondSpread, limit, firstLimit, secondLimit].every(Number.isFinite)) {
    throw new RangeError(
      `combine of "${name}" needs a finite number for each of firstSpread, secondSpread, limit, firstLimit, secondLimit`,
    );
  }
  if (!(firstSpread > 0 && secondSpread > 0)) {
    throw new RangeError(`the spreads of "${name}" must be above 0`);
  }
  if (!(band[0] <= firstLimit && firstLimit <= band[1])) {
    throw new RangeError(`the firstLimit of "${name}" must be inside its band`);
  }
}

function checkQuestions(questions: Array<[string, CascadeQuestion]>): void {
  if (questions.length === 0) {
    throw new RangeError("questions must name at least one question of the first model");
  }
  for (const [name, question] of questions) {
    const { band, instructions } = question;
    if (band !== undefined) {
      const [low, high] = band;
      if (!(0 <= low && low <= high && high <= 1)) {
        throw new RangeError(
          `the band of "${name}" must be [low, high] with 0 <= low <= high <= 1`,
        );
      }
      if (!instructions) {
        throw new RangeError(`"${name}" has a band, so it needs instructions for the second model`);
      }
    }
    checkCombine(name, question);
  }
}

function newStage(): CascadeStage {
  return { calls: 0, inputs: 0, inputTokens: 0, versions: [] };
}

function count(
  stage: CascadeStage,
  inputs: number,
  reply?: { version?: string; usage: { input_tokens: number } },
): void {
  stage.calls += 1;
  stage.inputs += inputs;
  if (reply === undefined) return;
  stage.inputTokens += reply.usage.input_tokens;
  if (reply.version !== undefined && !stage.versions.includes(reply.version)) {
    stage.versions.push(reply.version);
  }
}

/** Whether an answer has its type, and a predicate its probability. */
function isReadable(answer: DecisionAnswer | undefined): boolean {
  if (typeof answer?.type !== "string") return false;
  return answer.type !== "predicate" || Number.isFinite(answer.probability);
}

const SDK_ERROR_NAMES: ReadonlySet<string> = new Set(Object.keys(errors));

/**
 * Whether an error comes from a failed call, and not from the client refusing to send it, from other
 * code or from a cancellation.
 * `second_failures` in `packages/wire-fixtures/cascade.json` holds the rule and its cases for both SDKs.
 */
function isFailedCall(error: unknown): error is Error {
  const { name, statusCode } = (error ?? {}) as { name?: string; statusCode?: number };
  // By name too, because the other build of this package (ESM or CommonJS) has classes of its own.
  if (!(error instanceof SIEError) && !SDK_ERROR_NAMES.has(name ?? "")) return false;
  // Without a status the request was refused before it was sent.
  return name !== "RequestError" || statusCode !== undefined;
}

/** Throws `RequestError` unless the second model answered each question once. */
function checkSecondReply({ answers, usage }: DecisionResult, names: string[]): void {
  const missing = names.find((_, position) => !isReadable(answers?.[position]));
  let problem: string | undefined;
  if (missing !== undefined) problem = `no answer to "${missing}"`;
  else if (answers.length !== names.length) problem = "more answers than questions";
  else if (!Number.isFinite(usage?.input_tokens)) problem = "no usage";
  if (problem === undefined) return;
  throw new RequestError(`unreadable decisions response: ${problem}`, "INVALID_RESPONSE", 200);
}

function isUncertain(answer: DecisionAnswer, band: CascadeQuestion["band"]): boolean {
  if (answer.type === "refusal") return true;
  return (
    answer.type === "predicate" &&
    band !== undefined &&
    band[0] <= answer.probability &&
    answer.probability <= band[1]
  );
}

/** Run `task` over `items`, at most `limit` at once. After a failure no further task starts. */
async function forEachLimited<T>(
  items: T[],
  limit: number,
  task: (item: T) => Promise<void>,
): Promise<void> {
  let next = 0;
  let failed = false;
  const worker = async () => {
    while (!failed && next < items.length) {
      const item = items[next++] as T;
      try {
        await task(item);
      } catch (error) {
        failed = true;
        throw error;
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
}

/**
 * Answer every question about every input, asking the second model only where the
 * first is unsure.
 *
 * Throws `RangeError` for a malformed question before anything is sent. A failed
 * first-stage call rejects as `SIEClient.decisions` does, and so does a failed
 * second-stage call unless `onSecondError` is `"first"`. No partial result is
 * returned.
 */
export async function cascadeDecisions(
  client: Pick<SIEClient, "decisions">,
  request: CascadeRequest,
  options: CascadeOptions = {},
): Promise<CascadeResult> {
  const {
    maxConcurrency = 8,
    secondClient = client,
    secondOptions,
    onSecondError = "throw",
    ...callOptions
  } = options;
  if (!Number.isInteger(maxConcurrency) || maxConcurrency < 1) {
    throw new RangeError("maxConcurrency must be a positive integer");
  }
  if (onSecondError !== "throw" && onSecondError !== "first") {
    throw new RangeError('onSecondError must be "throw" or "first"');
  }
  // Copies, because the caller can change both between the calls.
  const asked = { ...request.questions };
  const inputs = [...request.inputs];
  const secondCallOptions = { ...callOptions, ...secondOptions };
  const questions = Object.entries(asked);
  checkQuestions(questions);
  const results = inputs.map(() => new Map<string, CascadeAnswer>());
  const open = new Map<number, string[]>();
  const first = newStage();
  const second = newStage();

  const route = (index: number, name: string, result: CascadeAnswer, uncertain: boolean) => {
    results[index]?.set(name, result);
    if (!uncertain || !asked[name]?.instructions) return;
    open.set(index, [...(open.get(index) ?? []), name]);
  };

  const size = Math.max(1, Math.min(MAX_INPUTS, Math.floor(MAX_ANSWERS / questions.length)));
  for (let start = 0; start < inputs.length; start += size) {
    const chunk = inputs.slice(start, start + size);
    const reply = await client.decisions(
      {
        model: request.firstModel,
        inputs: chunk,
        questions: questions.map(([name]): PredicateQuestion => ({ type: "predicate", name })),
        ...(request.firstLoraAdapter !== undefined && { lora_adapter: request.firstLoraAdapter }),
      },
      callOptions,
    );
    count(first, chunk.length, reply);
    reply.results.forEach((entry, offset) => {
      questions.forEach(([name, { band, combine }], position) => {
        if (entry.error !== undefined) {
          const tooLong = entry.error.code === TOO_LONG;
          route(start + offset, name, { stage: "none", error: entry.error }, tooLong);
          return;
        }
        const answer = entry.answers[position];
        if (answer === undefined) {
          throw new RequestError(
            `unreadable decisions response: no answer to "${name}"`,
            "INVALID_RESPONSE",
            200,
          );
        }
        const uncertain = isUncertain(answer, band);
        const result: CascadeAnswer = { stage: "first", answer, ...verdict(combine, answer) };
        if (uncertain && answer.type === "predicate") result.firstProbability = answer.probability;
        route(start + offset, name, result, uncertain);
      });
    });
  }

  second.inputs = open.size;
  // Each question with `combine` is asked alone, the others of an input together.
  const looks = [...open].flatMap(([index, names]): Array<[number, string[]]> => {
    const together = names.filter((name) => !asked[name]?.combine);
    const alone = names.filter((name) => asked[name]?.combine);
    const groups = [...(together.length > 0 ? [together] : []), ...alone.map((name) => [name])];
    return groups.map((group) => [index, group]);
  });

  await forEachLimited(looks, maxConcurrency, async ([index, names]) => {
    let reply: DecisionResult | undefined;
    let error: ErrorText | undefined;
    try {
      reply = await secondClient.decisions(
        {
          model: request.secondModel,
          input: inputs[index]?.input ?? "",
          questions: names.map(
            (name): PredicateQuestion => ({
              type: "predicate",
              name,
              instructions: asked[name]?.instructions,
            }),
          ),
          ...(request.secondLoraAdapter !== undefined && {
            lora_adapter: request.secondLoraAdapter,
          }),
        },
        secondCallOptions,
      );
      checkSecondReply(reply, names);
    } catch (caught) {
      const tooLong = caught instanceof RequestError && caught.code === TOO_LONG;
      if (!tooLong && (onSecondError === "throw" || !isFailedCall(caught))) throw caught;
      const { code } = caught as { code?: unknown };
      error = { code: typeof code === "string" ? code : caught.name, message: caught.message };
      reply = undefined;
    }
    count(second, 0, reply);
    names.forEach((name, position) => {
      const before = results[index]?.get(name);
      if (before === undefined) return;
      if (error !== undefined && onSecondError === "first") {
        before.secondError = { ...error };
        return;
      }
      const { firstProbability } = before;
      const answer = reply?.answers[position];
      const judged = {
        ...(firstProbability !== undefined && { firstProbability }),
        ...verdict(asked[name]?.combine, before.answer, answer),
      };
      if (answer !== undefined) {
        results[index]?.set(name, { stage: "second", answer, ...judged });
      } else if (error !== undefined) {
        // The first model was not certain enough for its answer to stand.
        const { score: _, ...rest } = judged;
        results[index]?.set(name, { stage: "none", error: { ...error }, ...rest });
      }
    });
  });
  return { results, first, second };
}
