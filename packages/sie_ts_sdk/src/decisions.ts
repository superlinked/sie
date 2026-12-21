/**
 * Request, response and checks of `SIEClient.decisions` (`POST /v1/decisions`).
 * Mirrors the Python SDK's `sie_sdk.decisions`.
 */

import { RequestError } from "./errors.js";
import type { RequestMetadata, ResponseUsage } from "./types.js";

/**
 * A yes or no question. A fixed-question model answers its own labels: `name`
 * is one of them and `instructions` may be omitted. Any other model needs
 * `instructions`.
 */
export interface PredicateQuestion {
  type: "predicate";
  name?: string;
  instructions?: string;
}

/** A question answered by exactly one of `choices`. */
export interface ChoiceQuestion {
  type: "choice";
  name?: string;
  instructions: string;
  choices: Array<{ value: boolean | string; description?: string }>;
}

/** A question answered on an ordinal scale of `levels`, lowest first. */
export interface ScoreQuestion {
  type: "score";
  name?: string;
  instructions: string;
  levels: Array<{ label: string; description?: string }>;
}

export type DecisionQuestion = PredicateQuestion | ChoiceQuestion | ScoreQuestion;

/** One entry of `inputs`: a text and, for a model that defines segments, its kind. */
export interface DecisionInput {
  input: string;
  segment?: string;
}

interface DecisionRequestBase {
  /** A decision model id. */
  model: string;
  /**
   * `predicate`, `choice` or `score` questions, in answer order. A
   * fixed-question model may omit them, meaning every label that applies.
   */
  questions?: DecisionQuestion[];
  /**
   * Declared LoRA name or source. `null` selects the base weights; omitted
   * keeps the profile's default.
   */
  lora_adapter?: string | null;
  /** Opaque privacy-preserving safety id. */
  safety_identifier?: string;
}

/** Questions about one text, or about text-only messages in conversation order. */
export interface DecisionRequest extends DecisionRequestBase {
  input: string | Array<Record<string, unknown>>;
  inputs?: undefined;
  /** The kind of content of `input`, for a model that defines segments. */
  segment?: string;
}

/** Fixed-question models only: many texts scored in one request. */
export interface DecisionBatchRequest extends DecisionRequestBase {
  inputs: DecisionInput[];
  input?: undefined;
  /** Set the segment on each entry of `inputs`. */
  segment?: undefined;
}

/** Options for `SIEClient.decisions`. */
export interface DecisionOptions {
  /** GPU type for this request */
  gpu?: string;
  /** Whether to wait for capacity */
  waitForCapacity?: boolean;
}

/** `probability` is the probability of yes. `name` echoes the question's name. */
export interface PredicateAnswer {
  type: "predicate";
  name: string | null;
  probability: number;
}

export interface ChoiceAnswer {
  type: "choice";
  name: string | null;
  choice: boolean | string;
  probabilities: Array<{ value: boolean | string; probability: number }>;
  confidence: number;
}

/** `score` is the expected level index. */
export interface ScoreAnswer {
  type: "score";
  name: string | null;
  score: number;
  probabilities: Array<{ value: number; label: string; probability: number }>;
  confidence: number;
}

/** The model declined to answer this question. */
export interface RefusalAnswer {
  type: "refusal";
  name: string | null;
}

/** The label does not apply to the input's segment. */
export interface NotApplicableAnswer {
  type: "not_applicable";
  name: string | null;
}

export type DecisionAnswer =
  | PredicateAnswer
  | ChoiceAnswer
  | ScoreAnswer
  | RefusalAnswer
  | NotApplicableAnswer;

/** Answers to one `input`, in question order. */
export interface DecisionResult {
  model: string;
  /** The weights' version id; present only for a model with a versioned scoring config. */
  version?: string;
  answers: DecisionAnswer[];
  usage: ResponseUsage;
  request?: RequestMetadata;
}

/**
 * The outcome of one of `inputs`: `answers`, or the `error` that says why the
 * model could not read it, for example `INPUT_TOO_LONG`.
 */
export type DecisionInputResult =
  | { answers: DecisionAnswer[]; error?: undefined }
  | { error: { message: string; code: string }; answers?: undefined };

/** One entry per input, in input order, all answered by one `version`. */
export interface DecisionBatchResult {
  model: string;
  version?: string;
  results: DecisionInputResult[];
  usage: ResponseUsage;
  request?: RequestMetadata;
}

/** Throws `RequestError` unless the request has exactly one of `input` and `inputs`. */
export function checkDecisionsRequest(req: DecisionRequest | DecisionBatchRequest): void {
  const missing = (value: unknown) => value === undefined || value === null;
  if (missing(req.input) === missing(req.inputs)) {
    throw new RequestError("pass exactly one of input and inputs", "INVALID_INPUT");
  }
}

function problemOf(
  data: Record<string, unknown>,
  inputs: DecisionInput[] | undefined,
): string | undefined {
  if (inputs === undefined) return Array.isArray(data.answers) ? undefined : "no answers list";
  const results = data.results;
  if (!Array.isArray(results)) return "no results list";
  if (results.length !== inputs.length) {
    return `${results.length} results for ${inputs.length} inputs`;
  }
  const readable = results.every(
    (entry) =>
      entry !== null &&
      typeof entry === "object" &&
      (Array.isArray(entry.answers) || (entry.error !== null && typeof entry.error === "object")),
  );
  return readable ? undefined : "a result with neither answers nor an error";
}

/** Throws `RequestError` when a 200 does not answer the request position by position. */
export function checkDecisionsResponse(
  data: Record<string, unknown>,
  inputs: DecisionInput[] | undefined,
  request?: RequestMetadata,
): void {
  const problem = problemOf(data, inputs);
  if (problem !== undefined) {
    throw new RequestError(
      `unreadable decisions response: ${problem}`,
      "INVALID_RESPONSE",
      200,
      undefined,
      undefined,
      request,
    );
  }
}
