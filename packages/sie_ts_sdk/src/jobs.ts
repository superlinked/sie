/**
 * Jobs surface (`client.jobs`) — pure helpers + wire types.
 *
 * The jobs API is the gateway's batch class. `client.jobs.submit(...)` binds to
 * `POST /v1/jobs`; this module owns the transport-free pieces (the
 * `source → operation → sink / when` slot mapping and result decoding) so they
 * mirror the Python SDK's `sie_sdk.jobs`.
 */

import { MalformedChunkError, RequestError } from "./errors.js";
import { parseCreditsDecimal } from "./internal/parsing.js";
import { unpackMessage } from "./msgpack.js";

/** Job lifecycle state (queued → running → terminal). */
export type JobState = "queued" | "running" | "succeeded" | "failed" | "suspended" | "cancelled";

/** Terminal states with no further transitions (job lifecycle). */
export const TERMINAL_JOB_STATES: ReadonlySet<JobState> = new Set([
  "succeeded",
  "failed",
  "suspended",
  "cancelled",
]);

/** One inline input item (the `/v1/encode` item contract: `{text}` / `{id,text}`). */
export type JobItem = { text?: string; id?: string } & Record<string, unknown>;

/**
 * A job source: inline items (a list, or a bare string = one text item). A bare
 * string that contains `://` is refused; pass such text in a list.
 */
export type JobSource = string | Array<string | JobItem>;

/** Options for `client.jobs.submit`. */
export interface SubmitJobOptions {
  /** Inline items; a bare string that contains `://` must be passed in a list. */
  source: JobSource;
  /** Model id (e.g. "BAAI/bge-m3"). */
  model: string;
  /** Job operation: encode | score | extract | parse | generate (default "encode"). */
  operation?: string;
  /** Sink: "return" (default); read the results with `client.jobs.results`. */
  sink?: string | null;
  /** Immediate trigger only: "now" (default); schedule/watch are unavailable. */
  when?: string | null;
  /** Encode output types (default: dense). */
  outputTypes?: string[];
  /**
   * One job-level operation map, applied uniformly to every item and forwarded
   * as-is: score → `options.query`, extract → `options.labels` /
   * `options.output_schema`, generate → sampling (e.g. `max_new_tokens`).
   */
  options?: Record<string, unknown> | null;
}

/** The preflight reservation echoed on submit / status. */
export interface JobPreflight {
  estimated_credits?: number;
  estimated_credits_decimal?: string;
  estimate_basis?: string;
}

/** One spawned chunk's settle metadata (`output.chunks[]`; results-as-refs). */
export interface JobChunk {
  seq?: number;
  items?: number;
  state?: string;
  ref?: string | null;
  units?: number | null;
  /**
   * Exact credits committed for this chunk, or `null` until the chunk's
   * settlement is acknowledged. A job settles per chunk, so these sum to the
   * job's `settled_credits` exactly. (Wire-shape field, like the rest of this
   * interface — snake_case as the API sends it.)
   */
  credits_charged?: number | null;
  /**
   * `credits_charged` with up to six decimals, such as `"0.140000"`, or `null`
   * when the chunk did not report it.
   */
  credits_charged_decimal?: string | null;
  /**
   * Immutable rate-book version that rated `credits_charged`. Present exactly
   * when `credits_charged` is.
   */
  rate_book_version?: string | null;
  error?: unknown;
}

/** The `201` envelope from `POST /v1/jobs`. */
export interface JobSubmitResult {
  id: string;
  object: string;
  operation: string;
  model: string;
  state: JobState;
  total_items?: number;
  chunks?: number;
  preflight?: JobPreflight;
}

/** A job's public status doc from `GET /v1/jobs/{id}` (refs, never payloads). */
export interface JobStatus {
  id: string;
  object: string;
  operation: string;
  model: string;
  state: JobState;
  execution?: "run";
  outcome?: string | null;
  error_code?: string | null;
  total_items?: number;
  completed_items?: number;
  preflight?: JobPreflight;
  settled_credits?: number;
  settled_credits_decimal?: string;
  created_at?: number;
  finished_at?: number | null;
  output?: { kind?: string; chunks?: JobChunk[] };
}

/**
 * Stable per-item job failure (mirrors the Python SDK's `JobItemErrorDetail`).
 *
 * Decoded from the failed item's `WorkResult` in a chunk ref: `code` is the
 * worker's `error_code` and `message` its free-text `error`. Either may be
 * absent, so both keys are optional.
 */
export interface JobItemErrorDetail {
  code?: string;
  message?: string;
}

/**
 * One decoded per-item result retrieved from a finished job's chunk refs.
 *
 * A `failed` chunk still writes a result ref carrying every item's
 * `WorkResult` — successful siblings AND the failures — so `success`
 * distinguishes them and `error` carries the failure reason when the item did
 * not succeed.
 */
export interface JobResultItem {
  /**
   * Per-item id echoed from the item's `WorkResult` (`id` or the wire's
   * `work_item_id`). Ids may be numbers, so `0` is a valid id, not absent.
   */
  id: string | number | null;
  success: boolean | null;
  units: unknown;
  dims: number | null;
  dense: number[] | Float32Array | null;
  /**
   * The item's whole result as the server sent it, or `null` when it failed.
   * Encode: an object with `dense`, `sparse` or `multivector`. Score: the list of
   * `item_id`, `score` and `rank`. Extract: an object with `entities` and the
   * other kinds. Generate: an object with `text` and `finish_reason`.
   */
  result: unknown;
  /** Why this item failed; absent on a success (and on a bare-count chunk error). */
  error?: JobItemErrorDetail;
}

/** A finished job's decoded results — the chunk refs read and unpacked. */
export interface JobResults {
  job_id: string;
  state: JobState | undefined;
  total_items: number | undefined;
  settled_credits: number | undefined;
  settled_credits_decimal: string | undefined;
  chunks: JobChunk[];
  retrieved: number;
  dims: number | null;
  items: JobResultItem[];
}

const SINK_RETURN = new Set(["return", "default"]);

const REMOVED_OPTIONS = [
  "connection",
  "sinkConnection",
  "fieldMap",
  "outputField",
  "execution",
  "idempotencyKey",
] as const;

function normItem(item: string | JobItem, index: number): JobItem {
  if (typeof item === "string") return { text: item };
  if (item !== null && typeof item === "object") return item;
  throw new RequestError(`item ${index} must be a string or an object`, "invalid_request", 400);
}

function resolveSource(source: JobSource): JobItem[] {
  if (Array.isArray(source)) {
    if (source.length === 0) {
      throw new RequestError("inline source has no items", "invalid_request", 400);
    }
    return source.map((item, i) => normItem(item, i));
  }
  // A bare URI is refused, never sent as text: it names data the job would not read.
  if (typeof source === "string" && source.trim() && !source.includes("://")) {
    return [{ text: source }];
  }
  throw new RequestError(
    "source must be inline items (a list or a text string), not a URI; pass text that contains '://' in a list",
    "invalid_request",
    400,
  );
}

function checkSink(sink: string | null | undefined): void {
  if (sink == null || SINK_RETURN.has(sink.trim().toLowerCase())) return;
  throw new RequestError(
    "sink must be omitted or 'return'; a job's results are read with jobs.results()",
    "invalid_request",
    400,
  );
}

/**
 * Untyped callers can still pass a removed option. Ignoring it would run a job
 * they did not ask for: `execution: "plan"` used to mean "do not run yet".
 */
function checkRemovedOptions(options: SubmitJobOptions): void {
  const given = options as unknown as Record<string, unknown>;
  const removed = REMOVED_OPTIONS.filter((name) => given[name] != null);
  if (removed.length === 0) return;
  throw new RequestError(
    `jobs.submit no longer accepts ${removed.join(", ")}; jobs take inline items only`,
    "invalid_request",
    400,
  );
}

function resolveWhen(when: string | null | undefined): Record<string, unknown> {
  if (when == null || when.trim() === "" || when.trim().toLowerCase() === "now") {
    return {};
  }
  throw new RequestError(
    `scheduled and watched jobs are not available; omit when or use "now" (got ${JSON.stringify(when)})`,
    "invalid_request",
    400,
  );
}

/**
 * Compose the `POST /v1/jobs` body from the source/op/sink/when slots.
 *
 * A thin, pure mapping onto inline `items`. Only the fields that are set ride
 * the wire.
 */
export function buildJobBody(options: SubmitJobOptions): Record<string, unknown> {
  const operation = options.operation ?? "encode";
  const body: Record<string, unknown> = {
    operation,
    model: options.model,
    items: resolveSource(options.source),
  };
  checkSink(options.sink);
  checkRemovedOptions(options);
  Object.assign(body, resolveWhen(options.when));
  if (options.outputTypes && options.outputTypes.length > 0) {
    body.output_types = options.outputTypes;
  }
  // One job-level operation map (score query / extract labels / generate
  // sampling), applied uniformly; an empty map stays off the wire (additive).
  if (options.options && Object.keys(options.options).length > 0) {
    body.options = options.options;
  }
  return body;
}

/** The chunk-ref metadata from a job status doc (`output.chunks` refs). */
export function jobChunks(jobDoc: JobStatus): JobChunk[] {
  const raw = jobDoc.output?.chunks ?? [];
  return raw.map((chunk) => ({
    seq: chunk.seq,
    items: chunk.items,
    state: chunk.state,
    ref: chunk.ref,
    units: chunk.units,
    credits_charged: chunk.credits_charged,
    credits_charged_decimal: parseCreditsDecimal(chunk.credits_charged_decimal) ?? null,
    rate_book_version: chunk.rate_book_version,
    error: chunk.error ?? null,
  }));
}

function toNumberArrayLike(value: unknown): number[] | Float32Array | null {
  if (value == null) return null;
  if (value instanceof Float32Array) return value;
  if (Array.isArray(value)) return value as number[];
  if (ArrayBuffer.isView(value)) return value as unknown as Float32Array;
  return null;
}

function denseInfo(dense: unknown): {
  dims: number | null;
  vector: number[] | Float32Array | null;
} {
  if (dense == null) return { dims: null, vector: null };
  if (typeof dense === "object" && !Array.isArray(dense) && !ArrayBuffer.isView(dense)) {
    const rec = dense as Record<string, unknown>;
    let raw: unknown = null;
    for (const key of ["values", "vector", "dense"]) {
      if (rec[key] != null) {
        raw = rec[key];
        break;
      }
    }
    const vector = toNumberArrayLike(raw);
    let dims = typeof rec.dims === "number" ? rec.dims : null;
    if (dims == null && vector != null) dims = vector.length;
    return { dims, vector };
  }
  const vector = toNumberArrayLike(dense);
  return { dims: vector != null ? vector.length : null, vector };
}

/**
 * Extract a per-item failure from a `WorkResult` map (`error`/`error_code`).
 *
 * The gateway writes every item's `WorkResult` into the chunk ref — including
 * failures, each carrying its own `error` (free text) and `error_code` — so a
 * caller can see WHY a specific item failed. Returns `undefined` when the item
 * reports no failure signal (a success, or a bare-count chunk error with no
 * per-item detail).
 */
function resultItemError(result: Record<string, unknown>): JobItemErrorDetail | undefined {
  const code = result.error_code;
  const message = result.error;
  if (code == null && message == null) return undefined;
  // Only strings reach the public shape. These values come off the wire
  // unvalidated, and this path now reads FAILED chunks too, so a non-string
  // `error_code` would otherwise be asserted straight through and violate
  // `JobItemErrorDetail` for the caller.
  const detail: JobItemErrorDetail = {};
  if (typeof code === "string") detail.code = code;
  if (typeof message === "string") detail.message = message;
  // A failure signalled only by non-string junk still counts as a failure;
  // returning `{}` keeps `error` present (truthy check) without lying about
  // the code or message.
  return detail;
}

/**
 * Decode one WorkResult map (from a chunk ref) into a per-item result.
 *
 * A failed item carries no `result_msgpack` but does carry `success: false`
 * plus an `error`/`error_code` pair, which surfaces as {@link
 * JobResultItem.error}.
 */
export function decodeResultItem(result: unknown): JobResultItem {
  const rec: Record<string, unknown> =
    result != null && typeof result === "object" ? (result as Record<string, unknown>) : {};
  const payload = rec.result_msgpack;
  let decoded: unknown = null;
  if (payload instanceof Uint8Array) {
    try {
      decoded = unpackMessage<unknown>(payload);
    } catch {
      decoded = null;
    }
  }
  const dense =
    decoded != null && typeof decoded === "object"
      ? (decoded as Record<string, unknown>).dense
      : null;
  const { dims, vector } = denseInfo(dense);
  // The wire id is `work_item_id`; older/inline results use `id`. The bare-count
  // chunk error names no ids, so a per-item id comes only from the item's own
  // WorkResult (never fabricated). `??` (not `||`) so a falsy-but-valid id — the
  // number `0` or an empty string — is preserved rather than replaced.
  // Validated, not asserted: an id of `{}` or a `success` of `"false"` would
  // otherwise be cast straight into the public shape. Anything off-contract
  // degrades to `null` rather than misrepresenting the wire.
  const rawId = rec.id ?? rec.work_item_id ?? null;
  const id = typeof rawId === "string" || typeof rawId === "number" ? rawId : null;
  const item: JobResultItem = {
    id,
    success: typeof rec.success === "boolean" ? rec.success : null,
    units: rec.units ?? null,
    dims,
    dense: vector,
    result: decoded,
  };
  const error = resultItemError(rec);
  if (error !== undefined) item.error = error;
  return item;
}

/**
 * Decode a chunk ref's msgpack `WorkResult` array into per-item results.
 *
 * @throws {MalformedChunkError} If the ref's bytes are not decodable msgpack or
 * do not decode to a list. The caller confines this (one bad chunk cannot sink
 * the whole `jobs.results()` call) and reports it as a decode fault, distinct
 * from an unpublished chunk. Per-item decoding stays defensive (see
 * {@link decodeResultItem}).
 */
export function decodeChunkBytes(raw: Uint8Array): JobResultItem[] {
  let results: unknown;
  try {
    results = unpackMessage<unknown>(raw);
  } catch (error) {
    // Normalize any decode failure to one signal.
    throw new MalformedChunkError(
      `chunk ref bytes are not decodable msgpack (${error instanceof Error ? error.name : typeof error})`,
    );
  }
  if (!Array.isArray(results)) {
    throw new MalformedChunkError("chunk ref bytes did not decode to a WorkResult array");
  }
  return results.map((r) => decodeResultItem(r));
}
