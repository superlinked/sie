/**
 * Two-stage decisions: a cheap model scores every input, a slower one reads only
 * the uncertain ones. Both stages are `POST /v1/decisions` calls, so nothing is
 * configured on the server. Mirrors the Python SDK's `sie_sdk.cascade`.
 */

import type { SIEClient } from "./client.js";
import type {
  DecisionAnswer,
  DecisionInput,
  DecisionOptions,
  DecisionResult,
  PredicateQuestion,
} from "./decisions.js";
import { RequestError } from "./errors.js";

// Limits of one /v1/decisions request.
const MAX_INPUTS = 512;
const MAX_ANSWERS = 16_384;
const TOO_LONG = "INPUT_TOO_LONG";

/**
 * How one question of the first model is routed. A first-stage probability
 * inside `band` (both ends included) sends the input to the second model, which
 * reads `instructions`. So does an input the first model finds too long or
 * declines. Without `instructions` the question is only ever asked of the first
 * model.
 */
export interface CascadeQuestion {
  band?: [low: number, high: number];
  instructions?: string;
}

/**
 * The answer to one question about one input. `stage` is `"none"` when neither
 * model could answer. `firstProbability` is what the first model said of an
 * input that went to the second.
 */
export type CascadeAnswer =
  | {
      stage: "first" | "second";
      answer: DecisionAnswer;
      error?: undefined;
      firstProbability?: number;
    }
  | {
      stage: "none";
      error: { message: string; code: string };
      answer?: undefined;
      firstProbability?: number;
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
}

/** One map from question name to answer per input, in input order, and what each stage cost. */
export interface CascadeResult {
  results: Array<Map<string, CascadeAnswer>>;
  first: CascadeStage;
  second: CascadeStage;
}

function checkQuestions(questions: Array<[string, CascadeQuestion]>): void {
  if (questions.length === 0) {
    throw new RangeError("questions must name at least one question of the first model");
  }
  for (const [name, { band, instructions }] of questions) {
    if (band === undefined) continue;
    const [low, high] = band;
    if (!(0 <= low && low <= high && high <= 1)) {
      throw new RangeError(`the band of "${name}" must be [low, high] with 0 <= low <= high <= 1`);
    }
    if (!instructions) {
      throw new RangeError(`"${name}" has a band, so it needs instructions for the second model`);
    }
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
 * Throws `RangeError` for a malformed question before anything is sent. A call
 * that fails for a reason other than its input being too long rejects as
 * `SIEClient.decisions` does, and no partial result is returned.
 */
export async function cascadeDecisions(
  client: Pick<SIEClient, "decisions">,
  request: CascadeRequest,
  options: CascadeOptions = {},
): Promise<CascadeResult> {
  const { maxConcurrency = 8, ...callOptions } = options;
  if (!Number.isInteger(maxConcurrency) || maxConcurrency < 1) {
    throw new RangeError("maxConcurrency must be a positive integer");
  }
  // Copies, because the caller can change both between the calls.
  const asked = { ...request.questions };
  const inputs = [...request.inputs];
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
      questions.forEach(([name, { band }], position) => {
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
        const result: CascadeAnswer = { stage: "first", answer };
        if (uncertain && answer.type === "predicate") result.firstProbability = answer.probability;
        route(start + offset, name, result, uncertain);
      });
    });
  }

  await forEachLimited([...open], maxConcurrency, async ([index, names]) => {
    let reply: DecisionResult | undefined;
    let error: { message: string; code: string } | undefined;
    try {
      reply = await client.decisions(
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
        callOptions,
      );
    } catch (caught) {
      if (!(caught instanceof RequestError) || caught.code !== TOO_LONG) throw caught;
      // The first model was not certain enough for its answer to stand.
      error = { code: TOO_LONG, message: caught.message };
    }
    count(second, 1, reply);
    names.forEach((name, position) => {
      const firstProbability = results[index]?.get(name)?.firstProbability;
      const kept = firstProbability === undefined ? {} : { firstProbability };
      const answer = reply?.answers[position];
      if (answer !== undefined) {
        results[index]?.set(name, { stage: "second", answer, ...kept });
      } else if (error !== undefined) {
        results[index]?.set(name, { stage: "none", error, ...kept });
      } else {
        throw new RequestError(
          `unreadable decisions response: no answer to "${name}"`,
          "INVALID_RESPONSE",
          200,
        );
      }
    });
  });
  return { results, first, second };
}
