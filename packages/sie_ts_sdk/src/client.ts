/**
 * SIE Client implementation
 *
 * @example
 * ```typescript
 * import { SIEClient } from "@superlinked/sie-sdk";
 *
 * const client = new SIEClient("http://localhost:8080");
 *
 * // Encode single item
 * const result = await client.encode("BAAI/bge-m3", { text: "Hello world" });
 * console.log(result.dense); // Float32Array
 *
 * // Batch encode
 * const results = await client.encode("BAAI/bge-m3", [
 *   { text: "First document" },
 *   { text: "Second document" },
 * ]);
 *
 * // With GPU routing and auto-retry for capacity
 * const resultWithGpu = await client.encode(
 *   "BAAI/bge-m3",
 *   { text: "Hello" },
 *   { gpu: "l4", waitForCapacity: true },
 * );
 *
 * await client.close();
 * ```
 */

import {
  type DecisionBatchRequest,
  type DecisionBatchResult,
  type DecisionOptions,
  type DecisionRequest,
  type DecisionResult,
  checkDecisionsRequest,
  checkDecisionsResponse,
} from "./decisions.js";
import {
  JobFailedError,
  LoraLoadingError,
  MalformedChunkError,
  PoolError,
  ProvisioningError,
  RequestError,
  SIEConnectionError,
  SIEStreamError,
  isSdkError,
} from "./errors.js";
import { detectImageFormat, toImageBytes } from "./images.js";
import type { ImageInput, ImageWireFormat } from "./images.js";
import {
  BACKPRESSURE_503_ERROR_CODES,
  DEFAULT_JOB_WAIT_POLL,
  DEFAULT_JOB_WAIT_TIMEOUT,
  DEFAULT_LEASE_RENEWAL_INTERVAL,
  DEFAULT_LONG_RUNNING_TIMEOUT,
  DEFAULT_PROVISION_TIMEOUT,
  DEFAULT_RETRY_DELAY,
  DEFAULT_TIMEOUT,
  HTTP_CLIENT_ERROR_MIN,
  HTTP_GATEWAY_TIMEOUT,
  HTTP_TOO_MANY_REQUESTS,
  JSON_CONTENT_TYPE,
  LORA_LOADING_DEFAULT_DELAY,
  LORA_LOADING_ERROR_CODE,
  LORA_LOADING_MAX_RETRIES,
  MODEL_LOADING_DEFAULT_DELAY,
  MODEL_LOADING_ERROR_CODE,
  MSGPACK_CONTENT_TYPE,
  PROVISIONING_ERROR_CODE,
  RESOURCE_EXHAUSTED_ERROR_CODE,
  RESOURCE_EXHAUSTED_MAX_RETRIES,
  SDK_VERSION_HEADER,
  SERVER_VERSION_HEADER,
} from "./internal/constants.js";
import {
  describeFetchError,
  fetchErrorCodes,
  isConnectionRefused,
} from "./internal/fetchErrors.js";
import {
  ESTIMATE_PATH,
  RECOMMEND_PATH,
  REQUEST_ID_HEADER,
  buildEstimateEnvelope,
  buildRecommendBody,
  getErrorCode,
  getErrorParam,
  getErrorText,
  getRetryAfter,
  handleError,
  isWireObject,
  parseCapacityInfo,
  parseCreditsDecimal,
  parseEncodeResults,
  parseExtractResults,
  parseGenerateResult,
  parseRequestMetadata,
  parseScoreResult,
  throwIfEstimateUnroutable,
  throwIfInputTooLong,
  throwIfModelLoadFailed,
  validateBatchResultCount,
  validateRequestId,
} from "./internal/parsing.js";
import { modelSegment, pathSegment } from "./internal/paths.js";
import {
  type GenerationRetryState,
  type ProvisioningOptions,
  admissionRetryDelay,
  generationRetryDelay,
  modelLoadingRetryDelay,
  nextOomRetryDelay,
  submitRetryDelay,
  throwFinalRefusal,
  withProvisioningRetry,
} from "./internal/provisioning.js";
import { applyRetryJitter, mustNotBeRetried, retryAfterOrDefault } from "./internal/retry.js";
import { safeLabel } from "./internal/text.js";
import { jsonText } from "./internal/wellFormed.js";
import {
  type JobResultItem,
  type JobResults,
  type JobStatus,
  type JobSubmitResult,
  type SubmitJobOptions,
  TERMINAL_JOB_STATES,
  buildJobBody,
  decodeChunkBytes,
  jobChunks,
} from "./jobs.js";
import { normalizeLoraOptions, validateLoraSelectors } from "./lora.js";
import { packMessage, unpackMessage } from "./msgpack.js";
import { SSECompletion, parseSseStream } from "./sse.js";
import {
  SYSTEM_ONE_OPTIONS,
  type SystemOneOptions,
  type SystemOneResult,
  type SystemOneState,
  systemOneRequest,
  systemOneResult,
} from "./systemone.js";
import type {
  Batch,
  BatchList,
  CapacityInfo,
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionOptions,
  ChatCompletionRequest,
  CostEstimate,
  CreatePoolOptions,
  EncodeItem,
  EncodeOptions,
  EncodeResult,
  ExtractItem,
  ExtractOptions,
  ExtractResult,
  FileDeleted,
  FileList,
  GenerateChunk,
  GenerateGrammar,
  GenerateOptions,
  GenerateResult,
  Item,
  ModelInfo,
  PoolInfo,
  PoolSpec,
  RecommendOptions,
  Recommendation,
  RequestMetadata,
  ResponseRequest,
  ResponseResult,
  ResponseStreamEvent,
  SIEClientOptions,
  File as SIEFile,
  ScoreOptions,
  ScoreResult,
  StatusMessage,
  StreamGenerateOptions,
  TimingInfo,
  VideoInput,
  WireModelInfo,
} from "./types.js";
import { SDK_VERSION } from "./version.js";

const JOB_RESULT_NOT_FOUND_ERROR_CODE = "RESULT_NOT_FOUND";
const JOB_RESULT_REF_MAX_REFRESHES = 3;
const TRANSIENT_JOB_POLL_STATUSES: ReadonlySet<number> = new Set([429, 502, 503, 504]);

function isTransientJobPollError(error: unknown): boolean {
  if (!isSdkError(error)) return false;
  if (error instanceof SIEConnectionError) return error.kind !== "other";
  if (error instanceof ProvisioningError) return true;
  const statusCode = (error as { statusCode?: unknown }).statusCode;
  return typeof statusCode === "number" && TRANSIENT_JOB_POLL_STATUSES.has(statusCode);
}

function jobPollRetryDelay(
  error: unknown,
  pollMs: number,
  remainingMs: number,
): number | undefined {
  const retryAfter = (error as { retryAfter?: unknown }).retryAfter;
  const hint = typeof retryAfter === "number" && Number.isFinite(retryAfter) ? retryAfter : 0;
  const delay = Math.max(hint, pollMs);
  if (delay >= remainingMs || !isTransientJobPollError(error)) return undefined;
  return delay;
}

/**
 * `jobs.results()` decodes chunk refs into per-item results. A non-terminal job
 * has no stable result set: its ref list is still growing, so decoding one would
 * return a partial subset indistinguishable from a partial-FAILURE subset. The
 * SDK refuses with this code rather than return a misleading partial.
 */
const JOB_NOT_TERMINAL_ERROR_CODE = "job_not_terminal";

/**
 * Wire keys `GET /v1/models/{model}` merges in for vanilla OpenAI
 * "retrieve model" clients. They are OpenAI-envelope scaffolding, not SIE
 * model metadata (`id` duplicates `name`; `object`/`owned_by` are constants;
 * `created` is a fixed sentinel), so `ModelInfo` neither declares nor carries
 * them. Pinned as deliberately excluded in
 * `packages/wire-fixtures/model_info.json`.
 */
type OpenAiCompatModelKeys = Partial<Record<"id" | "object" | "created" | "owned_by", unknown>>;

/**
 * Map a wire `/v1/models` entry to the client-facing shape.
 *
 * Total by construction: every key except the four camelCase renames and the
 * OpenAI-compat keys flows through the rest spread, so a field added to the
 * endpoint reaches callers without a code change here — only `ModelInfo` and
 * `WireModelInfo` need to declare it. The previous hardcoded allowlist silently
 * dropped everything it did not name.
 */
function toModelInfo(wire: WireModelInfo): ModelInfo {
  const {
    max_sequence_length,
    context_length,
    max_output_tokens,
    last_error,
    pending_generation,
    release_date,
    aliases,
    alias_loras,
    id: _id,
    object: _object,
    created: _created,
    owned_by: _ownedBy,
    ...rest
  } = wire as WireModelInfo & OpenAiCompatModelKeys;

  return {
    ...rest,
    // The one normalized field. A gateway always sends `aliases`, but a single
    // SIE server omits it entirely, and the rest spread would then hand the
    // caller `undefined` for a field `ModelInfo` declares as always present.
    aliases: aliases ?? [],
    ...(alias_loras !== undefined ? { aliasLoras: alias_loras } : {}),
    ...(max_sequence_length !== undefined ? { maxSequenceLength: max_sequence_length } : {}),
    ...(context_length !== undefined ? { contextLength: context_length } : {}),
    ...(max_output_tokens !== undefined ? { maxOutputTokens: max_output_tokens } : {}),
    ...(last_error !== undefined ? { lastError: last_error } : {}),
    ...(pending_generation !== undefined ? { pendingGeneration: pending_generation } : {}),
    ...(release_date !== undefined ? { releaseDate: release_date } : {}),
  };
}

/** The `client.jobs` batch namespace. */
export interface JobsNamespace {
  /**
   * Submit a batch job (`POST /v1/jobs`).
   *
   * The job is sent again, after the `Retry-After` wait, only when the gateway
   * refuses it before accepting it: `503 QUEUE_UNAVAILABLE` or
   * `503 KEY_STATE_UNAVAILABLE` with a usable `Retry-After`. Retries start
   * within one submit timeout (the client's `timeoutMs`, at least 120000 ms) of
   * the first attempt, or within `provisionTimeout` when that is shorter; after
   * that the refusal is thrown as a `ServerError`. A timeout, a lost connection
   * and every other error are thrown at once, because the job may already exist.
   */
  submit(options: SubmitJobOptions): Promise<JobSubmitResult>;
  /** Fetch a job's public status doc (`GET /v1/jobs/{id}`). */
  get(jobId: string): Promise<JobStatus>;
  /** List the org's jobs (`GET /v1/jobs`; scoped to the key's org). */
  list(): Promise<JobStatus[]>;
  /** Cancel a job (`POST /v1/jobs/{id}/cancel`); the hold's remainder releases. */
  cancel(jobId: string): Promise<JobStatus>;
  /**
   * Retrieve a terminal job's chunk refs and decode the per-item results.
   *
   * Every chunk that published a ref is read — including a `failed` chunk,
   * whose ref carries its SUCCESSFUL (already-billed) siblings alongside the
   * per-item failures; only chunks with no ref at all are skipped. Each item's
   * `success` and `error` distinguish the two.
   *
   * Throws a `job_not_terminal` `RequestError` (409) when the job has not
   * reached a terminal state — decoding one then would return a partial subset
   * indistinguishable from a partial-failure subset. Warns (via `console.warn`)
   * when fewer items are retrieved than `total_items`, and separately when a
   * chunk ref's bytes could not be decoded.
   */
  results(jobId: string): Promise<JobResults>;
  /**
   * Poll `get` until the job reaches a terminal state, then return its status.
   * Throws a `job_wait_timeout` `RequestError` if `timeoutMs` elapses first.
   * Mirrors the Python SDK's `jobs.wait` (default 600s timeout, 2s poll).
   *
   * With `raiseOnFailure: true` a non-successful terminal
   * (`failed`/`suspended`/`cancelled`) throws {@link JobFailedError} carrying
   * the status doc's `outcome`/`error_code`, so the failure is actionable
   * without re-reading the doc. The default is unchanged and back-compatible:
   * every terminal is returned as-is.
   */
  wait(
    jobId: string,
    options?: { timeoutMs?: number; pollMs?: number; raiseOnFailure?: boolean },
  ): Promise<JobStatus>;
}

/** Accepted upload payloads — the same shapes `fetch` sends as a body. */
export type FileUploadInput = Uint8Array | ArrayBuffer | string | Blob;

/**
 * The `client.files` OpenAI-compatible Files namespace. Method
 * names/args mirror `openai.files` so an `openai` → `sie-sdk` swap is mechanical.
 */
export interface FilesNamespace {
  /** Upload a file (`POST /v1/files`); `purpose` defaults to `"batch"`. */
  upload(
    file: FileUploadInput,
    options?: { purpose?: string; filename?: string },
  ): Promise<SIEFile>;
  /** OpenAI-exact alias for {@link upload} (`files.create({ file, purpose })`). */
  create(options: { file: FileUploadInput; purpose?: string; filename?: string }): Promise<SIEFile>;
  /** Fetch a file's metadata (`GET /v1/files/{id}`). */
  retrieve(fileId: string): Promise<SIEFile>;
  /** List the org's live files with OpenAI cursor/filter arguments. */
  list(options?: {
    after?: string;
    limit?: number;
    order?: "asc" | "desc";
    purpose?: string;
  }): Promise<SIEFile[]>;
  /** Return one file cursor page, including pagination metadata. */
  listPage(options?: {
    after?: string;
    limit?: number;
    order?: "asc" | "desc";
    purpose?: string;
  }): Promise<FileList>;
  /** Download a file's raw bytes (`GET /v1/files/{id}/content`). */
  content(fileId: string): Promise<Uint8Array>;
  /** Delete a file (`DELETE /v1/files/{id}`; additive OpenAI-parity surface). */
  delete(fileId: string): Promise<FileDeleted>;
}

/**
 * The `client.batches` OpenAI-compatible Batch namespace. A
 * batch is a job over an uploaded file's JSONL lines;
 * `list` / `cancel` are the additive OpenAI-parity completion of the surface.
 * Args are OpenAI's exact snake_case body keys, so an `openai` → `sie-sdk` swap
 * is mechanical.
 */
export interface BatchesNamespace {
  /**
   * Create a batch (`POST /v1/batches`); returns the Batch object. A refusal is
   * retried as for `client.jobs.submit`.
   */
  create(options: {
    input_file_id: string;
    endpoint?: string;
    completion_window?: string;
    metadata?: Record<string, unknown>;
  }): Promise<Batch>;
  /** Fetch a batch's status (`GET /v1/batches/{id}`). */
  retrieve(batchId: string): Promise<Batch>;
  /** List the org's batches; the historical array return is preserved. */
  list(options?: { after?: string; limit?: number }): Promise<Batch[]>;
  /** Return one batch cursor page, including pagination metadata. */
  listPage(options?: { after?: string; limit?: number }): Promise<BatchList>;
  /** Cancel a batch (`POST /v1/batches/{id}/cancel`; additive OpenAI-parity). */
  cancel(batchId: string): Promise<Batch>;
}

/** Helper to sleep for a given number of milliseconds */
function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

const SIE_BASE_URL_ENV = "SIE_BASE_URL";
const SIE_API_KEY_ENV = "SIE_API_KEY";
/**
 * SIE Serverless: the base URL of a client given an API key but no base URL,
 * and the origin `SIE_API_KEY` is scoped to while `SIE_BASE_URL` is unset.
 */
const SIE_SERVERLESS_BASE_URL = "https://api.superlinked.com";

/**
 * Read a non-blank environment variable. Undefined outside Node-like runtimes
 * and where reading the environment is not permitted (Deno without --allow-env
 * throws).
 */
function readEnv(name: string): string | undefined {
  try {
    const value = globalThis.process?.env?.[name]?.trim();
    return value ? value : undefined;
  } catch {
    return undefined;
  }
}

function urlOrigin(url: string): string | undefined {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.origin : undefined;
  } catch {
    return undefined;
  }
}

/**
 * The base URL a client connects to: `baseUrl`, then `SIE_BASE_URL`, then SIE
 * Serverless when an API key is available (a non-empty `apiKey`, or
 * `SIE_API_KEY` when `apiKey` is omitted). Without any of these, construction
 * fails instead of guessing a local server, so a deployment missing its key
 * reports that at once rather than retrying connections.
 */
function resolveBaseUrl(baseUrl: string | undefined, apiKey: string | undefined): string {
  if (baseUrl !== undefined) {
    return baseUrl;
  }
  const envBaseUrl = readEnv(SIE_BASE_URL_ENV);
  if (envBaseUrl !== undefined) {
    return envBaseUrl;
  }
  const hasApiKey = apiKey !== undefined ? apiKey !== "" : readEnv(SIE_API_KEY_ENV) !== undefined;
  if (hasApiKey) {
    return SIE_SERVERLESS_BASE_URL;
  }
  throw new TypeError(
    `baseUrl is required: pass it explicitly, set ${SIE_BASE_URL_ENV}, or set ${SIE_API_KEY_ENV} to use SIE Serverless (${SIE_SERVERLESS_BASE_URL}).`,
  );
}

/**
 * `SIE_API_KEY`, scoped to the origin named by `SIE_BASE_URL`, or to SIE
 * Serverless while `SIE_BASE_URL` is unset.
 */
function envApiKeyFor(baseUrl: string): string | undefined {
  const apiKey = readEnv(SIE_API_KEY_ENV);
  const envOrigin = urlOrigin(readEnv(SIE_BASE_URL_ENV) ?? SIE_SERVERLESS_BASE_URL);
  if (!apiKey || envOrigin === undefined || urlOrigin(baseUrl) !== envOrigin) {
    return undefined;
  }
  return apiKey;
}

const CONTENT_SAFE_MEDIA_TYPES = new Set([
  "application/json",
  "application/problem+json",
  "text/html",
]);

function terminalResponseDiagnostic(response: Response, bodyBytes: number): string {
  const rawContentType = response.headers.get("content-type");
  let contentType = "unknown";
  if (rawContentType !== null) {
    const candidate = rawContentType.split(";", 1)[0]?.trim().toLowerCase() ?? "";
    contentType = CONTENT_SAFE_MEDIA_TYPES.has(candidate) ? candidate : "other";
  }
  return `status=${response.status}, content_type=${contentType}, body_bytes=${bodyBytes}`;
}

function terminalResponseError(problem: string, response: Response, bodyBytes: number) {
  return new RequestError(
    `${problem} (${terminalResponseDiagnostic(response, bodyBytes)})`,
    undefined,
    response.status,
    undefined,
    undefined,
    parseRequestMetadata(response.headers),
  );
}

/** The error for a reply that decodes but lacks a member the SDK reads. */
function malformedReply(owner: string, problem: string, response: Response): RequestError {
  return new RequestError(
    `Malformed ${owner} response: ${problem}`,
    undefined,
    response.status,
    undefined,
    undefined,
    parseRequestMetadata(response.headers),
  );
}

/** A successful reply's JSON body, of any shape. */
function decodeJson(body: Uint8Array, response: Response, owner: string): unknown {
  try {
    return JSON.parse(new TextDecoder().decode(body));
  } catch {
    throw terminalResponseError(`Malformed ${owner} JSON response`, response, body.byteLength);
  }
}

async function parseTerminalJsonObject(
  response: Response,
  owner: string,
): Promise<Record<string, unknown>> {
  const body = new Uint8Array(await response.arrayBuffer());
  if (!response.ok) {
    throw terminalResponseError(`Unexpected ${owner} HTTP response`, response, body.byteLength);
  }
  const data = decodeJson(body, response, owner);
  if (!isWireObject(data)) {
    throw terminalResponseError(`Unexpected ${owner} response shape`, response, body.byteLength);
  }
  return data;
}

/** A successful encode, score or extract reply, whose `rows` member is a list of objects. */
async function parseTerminalMsgpackObject<Rows extends string>(
  response: Response,
  owner: string,
  rows: Rows,
): Promise<Record<string, unknown> & Record<Rows, Record<string, unknown>[]>> {
  const body = new Uint8Array(await response.arrayBuffer());
  let data: unknown;
  try {
    data = unpackMessage(body);
  } catch {
    throw terminalResponseError(
      `Malformed ${owner} MessagePack response`,
      response,
      body.byteLength,
    );
  }
  if (!isWireObject(data)) {
    throw terminalResponseError(`Unexpected ${owner} response shape`, response, body.byteLength);
  }
  const list = data[rows];
  if (!Array.isArray(list) || !list.every(isWireObject)) {
    throw malformedReply(owner, `${rows} is not a list of objects`, response);
  }
  return data as Record<string, unknown> & Record<Rows, Record<string, unknown>[]>;
}

const REMOTE_HEADER = "X-SIE-Remote";

function attachRequestMetadata<T extends { request?: RequestMetadata }>(
  results: T[],
  headers: Headers,
  body?: unknown,
): void {
  const metadata = parseRequestMetadata(headers, body);
  if (metadata === undefined) return;
  for (const result of results) {
    result.request = { ...metadata };
    if (metadata.usage !== undefined) result.request.usage = { ...metadata.usage };
  }
}

/** Enforce the JavaScript safe-integer contract before signed-i64 gateway transport. */
function validateGenerationSeed(seed: number): number {
  if (!Number.isSafeInteger(seed)) {
    throw new RangeError("seed must be a JavaScript safe integer");
  }
  return seed;
}

/** Validate the discriminated native grammar before issuing a billable request. */
function validateGenerateGrammar(grammar: GenerateGrammar | Record<string, unknown>): void {
  if (typeof grammar !== "object" || grammar === null || Array.isArray(grammar)) {
    throw new TypeError("grammar must be an object");
  }
  const allowed = new Set(["json_schema", "regex", "ebnf", "label", "strict"]);
  const unknown = Object.keys(grammar).filter((key) => !allowed.has(key));
  if (unknown.length > 0) {
    throw new TypeError(`grammar contains unsupported field(s): ${unknown.sort().join(", ")}`);
  }
  const variants = ["json_schema", "regex", "ebnf"].filter((key) => Object.hasOwn(grammar, key));
  if (variants.length !== 1) {
    throw new TypeError("grammar must contain exactly one of json_schema, regex, or ebnf");
  }
  const variant = variants[0];
  const value = grammar[variant as keyof GenerateGrammar];
  if (
    variant === "json_schema"
      ? typeof value !== "object" || value === null || Array.isArray(value)
      : typeof value !== "string"
  ) {
    throw new TypeError(
      variant === "json_schema"
        ? "grammar.json_schema must be an object"
        : `grammar.${variant} must be a string`,
    );
  }
  if (grammar.label !== undefined && grammar.label !== null && typeof grammar.label !== "string") {
    throw new TypeError("grammar.label must be a string");
  }
  if (
    grammar.strict !== undefined &&
    grammar.strict !== null &&
    typeof grammar.strict !== "boolean"
  ) {
    throw new TypeError("grammar.strict must be a boolean");
  }
}

/** Serialize the controls shared by blocking and streaming native generation. */
function applyGenerateOptions(body: Record<string, unknown>, options: GenerateOptions): void {
  validateLoraSelectors({ lora_adapter: options.loraAdapter });
  if (options.temperature !== undefined) body.temperature = options.temperature;
  if (options.topP !== undefined) body.top_p = options.topP;
  if (options.adapterOptions !== undefined) body.options = options.adapterOptions;
  if (options.stop !== undefined) body.stop = options.stop;
  if (options.frequencyPenalty !== undefined) body.frequency_penalty = options.frequencyPenalty;
  if (options.presencePenalty !== undefined) body.presence_penalty = options.presencePenalty;
  if (options.grammar !== undefined) {
    validateGenerateGrammar(options.grammar);
    body.grammar = options.grammar;
  }
  if (options.seed !== undefined) body.seed = validateGenerationSeed(options.seed);
  if (options.logitBias !== undefined) body.logit_bias = options.logitBias;
  if (options.routingKey !== undefined) body.routing_key = options.routingKey;
  if (options.promptCacheKey !== undefined) body.prompt_cache_key = options.promptCacheKey;
  if (options.safetyIdentifier !== undefined) body.safety_identifier = options.safetyIdentifier;
  if (options.loraAdapter !== undefined) body.lora_adapter = options.loraAdapter;
}

/** Derive an upload filename: an explicit override > a File/Blob `.name` > default. */
function resolveUploadFilename(file: FileUploadInput, filename?: string): string {
  if (filename) return filename;
  const name = (file as { name?: unknown }).name;
  if (typeof name === "string" && name.length > 0) {
    // A File's `.name` may include a path; keep just the basename.
    return name.split(/[/\\]/).pop() || "upload.jsonl";
  }
  return "upload.jsonl";
}

/** Sleep that can be cancelled via AbortSignal. Returns true if aborted. */
function abortableSleep(ms: number, signal: AbortSignal): Promise<boolean> {
  if (signal.aborted) return Promise.resolve(true);
  return new Promise((resolve) => {
    const onAbort = () => {
      clearTimeout(timeoutId);
      resolve(true);
    };
    const timeoutId = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve(false);
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

const _LEASE_RENEWAL_MAX_RETRIES = 5;

type ItemWithWireImages = Omit<Item, "images"> & { images?: ImageWireFormat[] };
type ItemForWire = Item | ItemWithWireImages;
type EncodeItemForWire = ItemForWire & { video?: VideoInput };

interface AudioWireFormat {
  data: Uint8Array;
  format?: string;
  sample_rate?: number;
}

type ExtractItemForWire = Omit<ExtractItem, "images" | "audio"> & {
  images?: ImageWireFormat[];
  audio?: AudioWireFormat;
};

function isImageWireFormat(image: ImageInput | ImageWireFormat): image is ImageWireFormat {
  return typeof image === "object" && image !== null && "data" in image;
}

/**
 * Wrap image bytes with the format their signature names, as the Python SDK
 * does. Bytes with an unrecognized signature keep the historical `jpeg` label;
 * the server reads the label as a hint and inspects the bytes itself.
 */
async function imageForWire(image: ImageInput | ImageWireFormat): Promise<ImageWireFormat> {
  if (isImageWireFormat(image)) {
    return image;
  }
  const data = await toImageBytes(image);
  const detected = detectImageFormat(data);
  return { data, format: detected === "unknown" ? "jpeg" : detected };
}

function imageBytesToBase64(data: Uint8Array): string {
  if (typeof Buffer !== "undefined") {
    return Buffer.from(data.buffer, data.byteOffset, data.byteLength).toString("base64");
  }
  let binary = "";
  const chunkSize = 32_768;
  for (let offset = 0; offset < data.length; offset += chunkSize) {
    binary += String.fromCharCode(...data.subarray(offset, offset + chunkSize));
  }
  return btoa(binary);
}

async function generationImagesForWire(
  images: (ImageInput | ImageWireFormat)[],
): Promise<{ data: string; format: ImageWireFormat["format"] }[]> {
  return Promise.all(
    images.map(async (image) => {
      const wire = await imageForWire(image);
      return { data: imageBytesToBase64(wire.data), format: wire.format };
    }),
  );
}

async function itemImagesForWire(item: Item): Promise<ItemForWire> {
  if (!item.images || item.images.length === 0) {
    return item;
  }
  return { ...item, images: await Promise.all(item.images.map(imageForWire)) };
}

async function itemsImagesForWire(items: Item[]): Promise<ItemForWire[]> {
  return Promise.all(items.map(itemImagesForWire));
}

async function encodeItemForWire(item: EncodeItem): Promise<EncodeItemForWire> {
  const { video, ...rest } = item;
  const wireItem = await itemImagesForWire(rest);
  if (!video) {
    return wireItem;
  }
  return { ...wireItem, video: video instanceof Uint8Array ? { data: video } : video };
}

async function itemsForEncodeWire(items: EncodeItem[]): Promise<EncodeItemForWire[]> {
  return Promise.all(items.map(encodeItemForWire));
}

async function extractItemForWire(item: ExtractItem): Promise<ExtractItemForWire> {
  const { images, audio, ...wireItem } = item;
  const wireImages = images ? await Promise.all(images.map(imageForWire)) : undefined;
  if (!audio) {
    return { ...wireItem, ...(wireImages === undefined ? {} : { images: wireImages }) };
  }
  if (audio instanceof Uint8Array) {
    return {
      ...wireItem,
      ...(wireImages === undefined ? {} : { images: wireImages }),
      audio: { data: audio },
    };
  }
  const { sampleRate, ...wireAudio } = audio;
  return {
    ...wireItem,
    ...(wireImages === undefined ? {} : { images: wireImages }),
    audio: {
      ...wireAudio,
      ...(sampleRate === undefined ? {} : { sample_rate: sampleRate }),
    },
  };
}

async function itemsForExtractWire(items: ExtractItem[]): Promise<ExtractItemForWire[]> {
  return Promise.all(items.map(extractItemForWire));
}

/**
 * Pluck a mid-stream `error` block out of a `ChatCompletionChunk` and
 * convert it to `SIEStreamError`, mirroring the shape `sse.rs` emits:
 * `{ message, type, param, code }`. Returns `null` when the chunk is a
 * normal delta. Defined at module scope so it has zero coupling to
 * `SIEClient` state.
 */
function validatedStreamRetryAfter(error: {
  code?: string;
  retry_after_s?: unknown;
}): number | undefined {
  const value = error.retry_after_s;
  return error.code === RESOURCE_EXHAUSTED_ERROR_CODE &&
    typeof value === "number" &&
    Number.isInteger(value) &&
    value >= 1 &&
    value <= 60
    ? value * 1_000
    : undefined;
}

function validatedStreamErrorParam(error: { param?: unknown }): string | null | undefined {
  return typeof error.param === "string" || error.param === null ? error.param : undefined;
}

function extractChatChunkError(chunk: ChatCompletionChunk): SIEStreamError | null {
  if (!chunk.error) return null;
  // The gateway request id rides in-band on the chat error chunk too (#3136)
  // — the `chatcmpl-*` id is not the correlation key gateway logs use, and
  // streamed responses have no terminal headers. Forward it for correlation.
  const requestId = validateRequestId(chunk.request_id);
  return new SIEStreamError(streamErrorMessage(chunk.error.message), {
    code: chunk.error.code,
    errorType: chunk.error.type,
    param: validatedStreamErrorParam(chunk.error),
    requestId,
    retryAfter: validatedStreamRetryAfter(chunk.error),
  });
}

function extractResponseEventError(event: ResponseStreamEvent): SIEStreamError | null {
  const record = event as unknown as Record<string, unknown>;
  if (record.error) return extractChatChunkError(record as unknown as ChatCompletionChunk);
  if (record.type !== "response.failed") return null;
  const response = record.response as Partial<ResponseResult> | undefined;
  const error = response?.error;
  return new SIEStreamError(streamErrorMessage(error?.message), { code: error?.code });
}

/** A stream error's message, or `"stream error"` when the server sent no text. */
function streamErrorMessage(message: unknown): string {
  return typeof message === "string" ? message : "stream error";
}

/**
 * Return only the `scheme://host[:port]` origin of `url`.
 *
 * Path, query, fragment, and any `user:password@` userinfo are dropped, so a
 * baseUrl carrying embedded credentials OR a token query parameter never
 * reaches a log line. Logging uses only —
 * requests still target the real URL. Falls back to a placeholder if the URL
 * cannot be parsed, so a malformed value never leaks verbatim.
 */
function urlOriginForLogging(url: string): string {
  return urlOriginForMessage(url) || "<redacted-url>";
}

/**
 * Only the `scheme://host[:port]` of `url`, for a message about a rejected
 * baseUrl, or `""` when it may not have one.
 *
 * Userinfo, path, query and fragment never appear, and control characters
 * are removed. A value shows nothing unless it starts with `scheme://` and a
 * character other than `/` or `\`, and has no tab, CR or LF. The URL parser
 * reads a host from `admin:secret@host:8080` (scheme "admin"), from
 * `https:/admin:12345/x@host` and from `https:admin:12345/x@host`, so in
 * those the "host" may be a user name and password. A value with `@` after
 * its host, such as `https://admin:12345/x@host` (a password with an
 * unencoded `/`), shows nothing either, because its "host" and "port" may be
 * part of the userinfo.
 *
 * The SDK never puts a caught error's own `message` into its messages or
 * warnings. fetch quotes an invalid header value (credential included) and
 * an unparsable URL (userinfo and query included). Only `error.name` and the
 * `cause` error codes are used. `tests/connectionErrorText.test.ts` sweeps
 * the sources for this.
 */
function urlOriginForMessage(url: string): string {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return "";
  }
  if (!parsed.host || !hasPlainAuthority(url) || hasAtAfterHost(url)) return "";
  // `parsed.host` is host[:port], IPv6 in brackets. `parsed.origin` is "null"
  // for a scheme other than http(s), so the origin is built explicitly.
  return safeLabel(`${parsed.protocol}//${parsed.host}`);
}

/**
 * Whether the raw `url` starts with `scheme://` and an authority character,
 * with no tab, CR or LF, so the host the parser reads is the one that follows
 * `//`. The parser accepts any run of `/` and `\` after a special scheme, none
 * included, and drops tab, CR and LF.
 */
function hasPlainAuthority(url: string): boolean {
  return /^[A-Za-z][A-Za-z0-9+.-]*:\/\/[^/\\]/.test(url) && !/[\t\n\r]/.test(url);
}

/**
 * Whether `@` appears after the authority of the raw `url`, so its "host" may
 * be userinfo. The raw text is checked because the parser removes dot
 * segments: in `https://admin:12345/x@host/..` it drops `x@host`.
 */
function hasAtAfterHost(url: string): boolean {
  const start = url.indexOf("//");
  if (start < 0) return false;
  const rest = url.slice(start + 2);
  // The authority ends at the first "/", "\", "?" or "#", as an http(s) parser reads it.
  const end = rest.search(/[/\\?#]/);
  return end >= 0 && rest.slice(end).includes("@");
}

/**
 * Fetch failure codes worth retrying: the connection could not be made, or the
 * peer dropped it before a response arrived. Mirrors the Python SDK's
 * transient connect errnos plus undici's own connect-timeout and socket codes.
 */
const TRANSIENT_FETCH_ERROR_CODES: ReadonlySet<string> = new Set([
  "ECONNREFUSED",
  "ECONNRESET",
  "ETIMEDOUT",
  "EHOSTUNREACH",
  "ENETUNREACH",
  "ENETDOWN",
  "EHOSTDOWN",
  "EAI_AGAIN",
  "EPIPE",
  "UND_ERR_CONNECT_TIMEOUT",
  "UND_ERR_SOCKET",
]);

/** Timeouts undici raises after the request was sent; never retried. */
const SENT_REQUEST_TIMEOUT_CODES: ReadonlySet<string> = new Set([
  "UND_ERR_HEADERS_TIMEOUT",
  "UND_ERR_BODY_TIMEOUT",
]);

/**
 * Convert a `fetch()` `TypeError` into a typed connection error.
 *
 * A URL-parse failure (e.g. a scheme-less baseUrl: Node throws
 * `TypeError: Failed to parse URL …` with `cause.code === "ERR_INVALID_URL"`)
 * is a permanent configuration error, NOT a transient network failure —
 * classify it as kind `"other"` so the connect-retry loops never spin on it,
 * and point at the fix. The remaining failures are classified by the error
 * codes on the `cause` chain: transient connection codes keep kind
 * `"connect"`; a timeout after the request was sent is `"timeout"`; any other
 * code (DNS name not found, TLS or certificate failures) is permanent and
 * `"other"`. A failure without a code (browser `fetch`) stays `"connect"`.
 */
function connectionErrorFromFetchTypeError(error: TypeError): SIEConnectionError {
  const codes = fetchErrorCodes(error);
  if (
    codes.includes("ERR_INVALID_URL") ||
    error.message.includes("Failed to parse URL") ||
    error.message.includes("Invalid URL")
  ) {
    return new SIEConnectionError(
      `Invalid request URL (${error.name}). baseUrl must be an absolute http(s) URL, e.g. "http://localhost:8080".`,
      "other",
    );
  }
  if (codes.length === 0) {
    return new SIEConnectionError(`Connection failed (${error.name})`, "connect");
  }
  const detail = describeFetchError(error);
  if (codes.some((code) => SENT_REQUEST_TIMEOUT_CODES.has(code))) {
    return new SIEConnectionError(
      `Request timed out waiting for the response: ${detail}. Not retried because the server may already be processing the request.`,
      "timeout",
    );
  }
  if (codes.every((code) => TRANSIENT_FETCH_ERROR_CODES.has(code))) {
    return new SIEConnectionError(`Connection failed: ${detail}`, "connect");
  }
  return new SIEConnectionError(`Connection failed: ${detail}`, "other");
}

/** Statuses for which `new Response` refuses a body. */
const NULL_BODY_STATUSES: ReadonlySet<number> = new Set([204, 205, 304]);

/**
 * The response with its body read into memory, so a later read cannot fail or
 * wait. Rejects when `signal` fires.
 *
 * In Node 22 and 24 a signal given to `fetch` stops ending the read of a body
 * once the garbage collector has run, so the read is cancelled here.
 */
async function bufferResponse(response: Response, signal: AbortSignal): Promise<Response> {
  const { status, statusText, headers } = response;
  const chunks: Uint8Array[] = [];
  const reader = response.body?.getReader();
  if (reader) {
    const cancel = () => {
      reader.cancel().catch(() => {});
    };
    signal.addEventListener("abort", cancel, { once: true });
    try {
      for (let read = await reader.read(); !read.done; read = await reader.read()) {
        chunks.push(read.value);
      }
    } finally {
      signal.removeEventListener("abort", cancel);
    }
    signal.throwIfAborted();
  }
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    },
  });
  // `fetch` passes on a status above 599 and any reason phrase. `new Response` refuses
  // the one, and in the other every character that is not Latin-1.
  const buffered = new Response(NULL_BODY_STATUSES.has(status) ? null : body, {
    status: Math.min(status, 599),
    statusText: statusText.replace(/[^\t\x20-\x7e\x80-\xff]/g, "?"),
    headers,
  });
  if (status > 599) Object.defineProperty(buffered, "status", { value: status });
  return buffered;
}

/**
 * `fetch` one buffered answer. `timeoutMs` covers the whole exchange, the body
 * included, so a cut or endless body rejects here as a lost connection or a
 * timeout does before the headers.
 */
async function fetchBuffered(
  url: string,
  init: Omit<RequestInit, "signal">,
  timeoutMs: number,
): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, { ...init, signal: controller.signal });
    requireVisibleManualRedirect(response);
    return await bufferResponse(response, controller.signal);
  } finally {
    clearTimeout(timeoutId);
  }
}

/** {@link fetchBuffered} with a lost connection or a timeout as `SIEConnectionError`. */
async function exchange(
  url: string,
  init: Omit<RequestInit, "signal">,
  timeoutMs: number,
): Promise<Response> {
  try {
    return await fetchBuffered(url, init, timeoutMs);
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") {
      throw new SIEConnectionError(`Request timeout after ${timeoutMs}ms`, "timeout");
    }
    if (error instanceof TypeError) {
      throw connectionErrorFromFetchTypeError(error);
    }
    throw error;
  }
}

/** The longest delay a timer takes; a longer one fires at once. */
const MAX_TIMEOUT_MS = 2_147_483_647;

/** `timeoutMs` when a timer can wait that long. */
function checkedTimeout(timeoutMs: number): number {
  if (!(timeoutMs > 0 && timeoutMs <= MAX_TIMEOUT_MS)) {
    throw new RangeError(
      `timeoutMs must be a number of milliseconds above 0 and at most ${MAX_TIMEOUT_MS}`,
    );
  }
  return timeoutMs;
}

/**
 * Refuse a value that cannot be sent in a header, without repeating it.
 * `fetch` itself removes white space at the end of a header.
 */
function checkHeaderValue(value: string, label: string): void {
  let end = value.length;
  while (end > 0 && "\t\n\r ".includes(value.charAt(end - 1))) end -= 1;
  if (/[^\x20-\x7e]/.test(value.slice(0, end))) {
    throw new TypeError(
      `${label} holds a control character or a non-ASCII character and cannot be sent as a header`,
    );
  }
}

/** A timer that does not keep a Node process running. */
function backgroundTimeout(run: () => void, delayMs: number): ReturnType<typeof setTimeout> {
  const timer = setTimeout(run, delayMs);
  // A browser's timer is a number.
  (timer as { unref?: () => void }).unref?.();
  return timer;
}

/** The error for a refused pool request, with the server's own text when it sent one. */
async function poolError(action: string, name: string, response: Response): Promise<PoolError> {
  const text = (await getErrorText(response)) ?? (response.statusText || `HTTP ${response.status}`);
  return new PoolError(`Failed to ${action} pool '${safeLabel(name)}': ${safeLabel(text)}`, name);
}

const MODAL_CONTINUATION_MAX_HOPS = 20;
const MODAL_ATTEMPT_TOKEN_QUERY_KEY = "__modal_attempt_token";

/** Resolve only Modal's documented result URL on the exact configured origin. */
function modalContinuationUrl(baseUrl: string, response: Response): string | undefined {
  if (response.status !== 303) return undefined;
  const location = response.headers.get("location");
  const hasControlCharacter = [...(location ?? "")].some((character) => {
    const codePoint = character.codePointAt(0) ?? 0;
    return codePoint <= 0x1f || codePoint === 0x7f;
  });
  if (!location || location.length > 8192 || hasControlCharacter) {
    return undefined;
  }
  try {
    const base = new URL(baseUrl);
    const resolved = new URL(location, `${baseUrl.replace(/\/$/, "")}/`);
    const tokens = resolved.searchParams.getAll(MODAL_ATTEMPT_TOKEN_QUERY_KEY);
    if (
      resolved.origin !== base.origin ||
      resolved.username !== "" ||
      resolved.password !== "" ||
      resolved.hash !== "" ||
      tokens.length !== 1 ||
      tokens[0] === ""
    ) {
      return undefined;
    }
    return resolved.toString();
  } catch {
    return undefined;
  }
}

function requireVisibleManualRedirect(response: Response): void {
  if (response.type === "opaqueredirect") {
    throw new SIEConnectionError(
      "Modal result continuations require a server-side Fetch runtime that exposes manual redirect status and Location",
      "other",
    );
  }
}

/**
 * `params.options` for a native primitive: the caller's runtime options with
 * the typed fields laid over them, or `undefined` when neither is set so the
 * member stays off the wire.
 */
function runtimeOptions(
  adapterOptions: Record<string, unknown> | undefined,
  typed: Record<string, unknown>,
): Record<string, unknown> | undefined {
  const normalized = normalizeLoraOptions(adapterOptions);
  const set = Object.fromEntries(Object.entries(typed).filter(([, value]) => value !== undefined));
  if (adapterOptions === undefined && Object.keys(set).length === 0) {
    return undefined;
  }
  return { ...normalized, ...set };
}

/** The response-level timing block, in the camelCase `TimingInfo` shape. */
function timingFromWire(timing: unknown): TimingInfo | undefined {
  if (typeof timing !== "object" || timing === null || Array.isArray(timing)) {
    return undefined;
  }
  const wire = timing as Record<string, unknown>;
  const ms = (key: string): number | undefined => {
    const value = wire[key];
    return typeof value === "number" ? value : undefined;
  };
  return {
    totalMs: ms("total_ms"),
    queueMs: ms("queue_ms"),
    tokenizationMs: ms("tokenization_ms"),
    inferenceMs: ms("inference_ms"),
  };
}

/**
 * Codes of a refusal that comes before any generation started. As the first
 * event of a stream they mean the same as in an HTTP `503`.
 */
const FIRST_EVENT_REFUSAL_CODES: ReadonlySet<string | undefined> = new Set([
  PROVISIONING_ERROR_CODE,
  MODEL_LOADING_ERROR_CODE,
  RESOURCE_EXHAUSTED_ERROR_CODE,
  ...BACKPRESSURE_503_ERROR_CODES,
]);

/** The HTTP `503` a refusal would have been, had it come before the stream opened. */
function refusalFromFirstEvent({
  code,
  message,
  param,
  requestId,
  retryAfter,
}: SIEStreamError): Response {
  const headers = new Headers({ "Content-Type": JSON_CONTENT_TYPE });
  if (requestId !== undefined) headers.set(REQUEST_ID_HEADER, requestId);
  if (retryAfter !== undefined) headers.set("Retry-After", String(retryAfter / 1000));
  return new Response(jsonText({ error: { code, message, param } }), { status: 503, headers });
}

/** SIE-native chunk variant — see `sse.rs::build_generate_chunk_event`. */
function extractGenerateChunkError(chunk: GenerateChunk): SIEStreamError | null {
  if (!chunk.error) return null;
  // The gateway request id rides in-band on the error chunk (streamed
  // responses have no terminal headers), so forward it for correlation (#3136).
  const requestId = validateRequestId(chunk.request_id);
  return new SIEStreamError(streamErrorMessage(chunk.error.message), {
    code: chunk.error.code,
    param: validatedStreamErrorParam(chunk.error),
    requestId,
    retryAfter: validatedStreamRetryAfter(chunk.error),
  });
}

/**
 * SIE Client for embedding, scoring, and extraction.
 *
 * The client is async-only (no synchronous methods) and uses native fetch.
 * It handles msgpack serialization, error parsing, and retry logic.
 *
 * @example Resource pool usage
 * ```typescript
 * const client = new SIEClient("http://gateway:8080");
 *
 * // Create a logical pool backed by the cluster's default worker queue
 * await client.createPool("eval-bench", { l4: 2 });
 *
 * // Use pool for requests
 * await client.encode("BAAI/bge-m3", { text: "Hello" }, { gpu: "eval-bench/l4" });
 *
 * // Check pool status
 * const pool = await client.getPool("eval-bench");
 * console.log(`Pool state: ${pool?.status.state}`);
 *
 * // Clean up
 * await client.deletePool("eval-bench");
 * await client.close();
 * ```
 */
export class SIEClient {
  private readonly baseUrl: string;
  private readonly timeout: number;
  private readonly gpu?: string;
  private readonly apiKey?: string;
  private readonly defaultWaitForCapacity: boolean;
  private readonly provisionTimeout: number;
  private readonly remote?: "forbid";

  /** Batch class — `POST/GET /v1/jobs` on the keyed gateway. */
  readonly jobs: JobsNamespace;
  /** OpenAI-compatible Files API — `POST/GET /v1/files`. */
  readonly files: FilesNamespace;
  /** OpenAI-compatible Batch API — `POST/GET /v1/batches`. */
  readonly batches: BatchesNamespace;

  // Pool state: track created pools and their lease renewal scheduling
  private readonly pools: Map<
    string,
    {
      timeoutId: ReturnType<typeof setTimeout> | null;
      abortController: AbortController;
      isRenewing: boolean;
    }
  > = new Map();

  // Version negotiation state
  private versionWarningLogged = false;

  // Note: LoRA and model loading retry counters are now local to each method
  // to avoid interference between concurrent requests

  /**
   * Create a new SIE client.
   *
   * @param baseUrl - Base URL of the SIE server (e.g., "http://localhost:8080").
   *   When omitted, the `SIE_BASE_URL` environment variable is used; without
   *   it, SIE Serverless (`https://api.superlinked.com`) is used when an API
   *   key is available (`options.apiKey` or `SIE_API_KEY`). With neither a
   *   base URL nor a key, construction throws a `TypeError`. A user name, a
   *   password, a query or a fragment also throws one. An `@` in the path must
   *   be percent-encoded as `%40`; otherwise construction throws a
   *   `TypeError`, because the host could be part of a password with an
   *   unencoded `/`.
   * @param options - Client options
   */
  constructor(baseUrl?: string, options: SIEClientOptions = {}) {
    const url = resolveBaseUrl(baseUrl, options.apiKey);
    if (typeof url !== "string") {
      throw new TypeError(
        `Invalid baseUrl (not shown): must be a string, e.g. "http://localhost:8080", not ${typeof url}.`,
      );
    }
    // Validate eagerly: a scheme-less baseUrl ("localhost:8080") would
    // otherwise only surface at request time as a fetch `TypeError`.
    let parsed: URL | undefined;
    try {
      parsed = new URL(url);
    } catch {
      parsed = undefined;
    }
    // `new URL()` normalizes `http:/v1`, `http:///v1`, `https:///v1` to a
    // bogus host `"v1"` (WHATWG slash-coalescing), so those pass a `hostname`
    // check while silently targeting the wrong host. Require a real
    // `scheme://<authority>`, as `hasPlainAuthority` reads it: `//` followed by
    // a character other than `/` or `\`, and no tab, CR or LF anywhere.
    if (
      !parsed ||
      (parsed.protocol !== "http:" && parsed.protocol !== "https:") ||
      !parsed.hostname ||
      !hasPlainAuthority(url)
    ) {
      const shown = urlOriginForMessage(url);
      throw new TypeError(
        `Invalid baseUrl ${shown ? `"${shown}"` : "(not shown)"}: must be an absolute http(s) URL with a host, e.g. "http://localhost:8080".`,
      );
    }
    if (hasAtAfterHost(url)) {
      // In `https://admin:12345/x@host` the "host" and "port" are part of a
      // password with an unencoded "/", so the value is not shown.
      throw new TypeError(
        'Invalid baseUrl (not shown): "@" may appear only in the userinfo before the host. Percent-encode it as %40 in a path, query or fragment.',
      );
    }
    if (parsed.username !== "" || parsed.password !== "") {
      throw new TypeError(
        `Invalid baseUrl "${urlOriginForMessage(url)}": must not hold a user name or password. Pass apiKey instead.`,
      );
    }
    if (/[?#]/.test(url)) {
      throw new TypeError(
        `Invalid baseUrl "${urlOriginForMessage(url)}": must not hold a query or a fragment, because request paths are added to its end.`,
      );
    }
    // Remove trailing slashes, without a regex: `/\/+$/` backtracks
    // quadratically on a long run of slashes that is not at the end.
    let end = url.length;
    while (end > 0 && url.charCodeAt(end - 1) === 0x2f) {
      end -= 1;
    }
    this.baseUrl = url.slice(0, end);
    // `timeoutMs` is the unit-encoded name; `timeout` is a deprecated alias
    // for the same MILLISECONDS value. `timeoutMs` wins if both are set.
    this.timeout = checkedTimeout(options.timeoutMs ?? options.timeout ?? DEFAULT_TIMEOUT);
    this.gpu = options.gpu;
    if (this.gpu) checkHeaderValue(this.gpu, "gpu");
    this.apiKey = options.apiKey ?? envApiKeyFor(this.baseUrl);
    if (this.apiKey) checkHeaderValue(this.apiKey, "apiKey");
    // BREAKING CHANGE (0.7): default flipped from `false` to `true` to match
    // the Python SDK (`wait_for_capacity=True`). Callers that relied on
    // fail-fast 503 PROVISIONING / connect-error behaviour must now pass
    // `waitForCapacity: false` explicitly.
    this.defaultWaitForCapacity = options.waitForCapacity ?? true;
    this.provisionTimeout = options.provisionTimeout ?? DEFAULT_PROVISION_TIMEOUT;
    if (options.remote !== undefined && options.remote !== "forbid") {
      throw new TypeError(
        `remote must be "forbid" or omitted, got ${JSON.stringify(options.remote)}`,
      );
    }
    this.remote = options.remote;

    // First-class batch surface.
    this.jobs = {
      submit: (submitOptions) => this.jobSubmit(submitOptions),
      get: (jobId) => this.jobGet(jobId),
      list: () => this.jobList(),
      cancel: (jobId) => this.jobCancel(jobId),
      results: (jobId) => this.jobResults(jobId),
      wait: (jobId, options) => this.jobWait(jobId, options),
    };
    // OpenAI-compatible Files + Batches surface — a base_url
    // swap makes an `openai` batch caller work unchanged.
    this.files = {
      upload: (file, options) => this.fileUpload(file, options),
      create: (options) => this.fileUpload(options.file, options),
      retrieve: (fileId) => this.fileRetrieve(fileId),
      list: (options) => this.fileList(options),
      listPage: (options) => this.fileListPage(options),
      content: (fileId) => this.fileContent(fileId),
      delete: (fileId) => this.fileDelete(fileId),
    };
    this.batches = {
      create: (options) => this.batchCreate(options),
      retrieve: (batchId) => this.batchRetrieve(batchId),
      list: (options) => this.batchList(options),
      listPage: (options) => this.batchListPage(options),
      cancel: (batchId) => this.batchCancel(batchId),
    };
  }

  /**
   * Get the base URL of the SIE server.
   *
   * @returns The normalized base URL (without trailing slash)
   */
  getBaseUrl(): string {
    return this.baseUrl;
  }

  /**
   * Encode a single item.
   *
   * @param model - Model name (e.g., "BAAI/bge-m3")
   * @param item - Item to encode
   * @param options - Encode options
   * @returns Encode result with embeddings
   */
  async encode(model: string, item: EncodeItem, options?: EncodeOptions): Promise<EncodeResult>;

  /**
   * Encode multiple items.
   *
   * @param model - Model name (e.g., "BAAI/bge-m3")
   * @param items - Items to encode
   * @param options - Encode options
   * @returns Array of encode results in same order as input
   */
  async encode(
    model: string,
    items: EncodeItem[],
    options?: EncodeOptions,
  ): Promise<EncodeResult[]>;

  /**
   * Encode one or more items.
   */
  async encode(
    model: string,
    items: EncodeItem | EncodeItem[],
    options: EncodeOptions = {},
  ): Promise<EncodeResult | EncodeResult[]> {
    const isSingleItem = !Array.isArray(items);
    const itemsArray = isSingleItem ? [items] : items;
    const itemsForWire = await itemsForEncodeWire(itemsArray);

    // Build request body - model is in URL path, not body
    // Wire format uses snake_case
    const body: Record<string, unknown> = {
      items: itemsForWire,
    };

    // Add params if any are specified
    const params: Record<string, unknown> = {};
    if (options.outputTypes) {
      params.output_types = options.outputTypes;
    }
    if (options.instruction !== undefined) {
      params.instruction = options.instruction;
    }
    const encodeOptions = runtimeOptions(options.adapterOptions, { is_query: options.isQuery });
    if (encodeOptions !== undefined) {
      params.options = encodeOptions;
    }
    if (options.outputDtype !== undefined) {
      params.output_dtype = options.outputDtype;
    }
    if (Object.keys(params).length > 0) {
      body.params = params;
    }

    const waitForCapacity = options.waitForCapacity ?? this.defaultWaitForCapacity;
    const { pool, gpu } = this.parseGpuParam(options.gpu);

    // Model is in URL path: /v1/encode/{model}
    const response = await this.requestWithRetry(
      `/v1/encode/${modelSegment(model)}`,
      body,
      pool,
      gpu,
      waitForCapacity,
      model,
    );

    // Wire format response: {"model": "...", "items": [...], "timing": {...}}
    const data = await parseTerminalMsgpackObject(response, "encode", "items");

    const results = parseEncodeResults(data.items);
    // The model and the timing breakdown describe the whole response; repeat
    // them on each result, as the Python SDK does.
    const timing = timingFromWire(data.timing);
    for (const result of results) {
      if (typeof data.model === "string" && data.model) result.model = data.model;
      if (timing !== undefined) result.timing = { ...timing };
    }
    attachRequestMetadata(results, response.headers, data);
    // Guard the 1:1 input-to-output contract before any positional access
    // (`results[0]` below, or index-based reassembly in callers). The queue
    // path returns mixed-success batches as 200 with only the successful
    // items, so a desynced count would otherwise misalign every
    // zip-inputs-to-outputs consumer.
    validateBatchResultCount(
      results,
      itemsForWire,
      model,
      "encode",
      parseRequestMetadata(response.headers),
    );

    if (isSingleItem) {
      const first = results[0];
      if (!first) {
        throw new Error("No results returned from encode");
      }
      return first;
    }
    return results;
  }

  /**
   * Price a request WITHOUT running it (`POST /v1/estimate`).
   *
   * The gateway plans the request through the same reservation planner the
   * metered path runs, against the same active rate book, and returns the plan
   * instead of holding it: no dispatch, no reservation, no credits consumed.
   * The quote is the CONSERVATIVE ceiling the live path would hold —
   * settlement bills the authoritative counts against that plan and releases
   * the rest, so the real charge is at most `estimated_credits`.
   *
   * @param endpoint - The exact target path, e.g. `"/v1/encode/BAAI/bge-m3"`
   *   (native, model in the path) or `"/v1/chat/completions"`
   *   (OpenAI-compatible, model in `request.model`).
   * @param request - The verbatim body you would send to `endpoint`. Passed
   *   through untouched — a body the SDK reshaped would be a quote for a
   *   request you never send.
   * @param options.timeout - Per-call timeout override in milliseconds.
   * @returns The planned units, applied rates, credits, and the active rate
   *   book's version + digest.
   * @throws {EstimateUnroutableError} If the active book cannot price the
   *   request. Same verdict the real request would get; the message names the
   *   unpriced identity or the dimension the planner could not bound.
   * @throws {RequestError} If the target body is invalid, with the same
   *   status/code the target route itself would return. In particular a
   *   `404 MODEL_NOT_FOUND` means this data plane does not serve the model at
   *   all — the estimate checks routability, not just priceability, so it never
   *   quotes a request that would 404.
   *
   * @example
   * ```typescript
   * const quote = await client.estimate("/v1/encode/BAAI/bge-m3", {
   *   items: [{ text: "Hello" }],
   * });
   * console.log(quote.estimated_credits, quote.rate_book_version);
   * ```
   */
  async estimate(
    endpoint: string,
    request: Record<string, unknown>,
    options: { timeout?: number } = {},
  ): Promise<CostEstimate> {
    const body = buildEstimateEnvelope(endpoint, request);
    const response = await this.exchangeJson(
      ESTIMATE_PATH,
      "POST",
      body,
      options.timeout ?? this.timeout,
      throwIfEstimateUnroutable,
    );
    const quote = await parseTerminalJsonObject(response, "estimate");
    const { estimated_credits_decimal, ...rest } = quote as unknown as CostEstimate;
    const decimal = parseCreditsDecimal(estimated_credits_decimal);
    return decimal === undefined ? rest : { ...rest, estimated_credits_decimal: decimal };
  }

  /**
   * Ask which model to use for a task family (`POST /v1/recommend`).
   *
   * Read-only and non-billable: no dispatch, no reservation, no credits. The
   * managed gateway answers from evidence compiled into the release it is
   * running, so the recommendation and the `/v1/catalog` entry it names can
   * never disagree.
   *
   * The answer always states its `basis`. `ranked` means two or more of the
   * family's choices were measured on the same benchmark, so the ordering
   * rests on a comparison somebody ran. `curated` means evidence exists but no
   * two choices share a benchmark, so the pick is the catalog's judgement.
   * `no_evidence` means the family cites nothing. Read it before trusting a
   * pick.
   *
   * @param task - A catalog task family id, e.g. `"rerank"`. A 404 names every
   *   id this release recommends for.
   * @param options.targetLanguage - Optional exact locale code of the language
   *   you want output in, e.g. `"ja_JP"`. When the release compared the
   *   family's choices for that language, `best` is that language's winner and
   *   the answer adds `target_language` and `language_evidence_ref`. Any other
   *   value, including another spelling such as `"ja-JP"`, returns the answer
   *   you would get without it.
   * @param options.timeout - Per-call timeout override in milliseconds.
   * @returns The family's `fast` and/or `best` picks, each with its alias,
   *   evidence refs, and `evidence_guarded`. Both are optional: a pick names
   *   only a model this release can serve.
   * @throws {RequestError} 400 for an empty or malformed `task` or a
   *   non-string `targetLanguage`; 404 when the task family is unknown to this
   *   release.
   *
   * @example
   * ```typescript
   * const pick = await client.recommend("translation", { targetLanguage: "ja_JP" });
   * console.log(pick.best?.runtime_id, pick.target_language);
   * ```
   */
  async recommend(task: string, options: RecommendOptions = {}): Promise<Recommendation> {
    const response = await this.exchangeJson(
      RECOMMEND_PATH,
      "POST",
      buildRecommendBody(task, options.targetLanguage),
      options.timeout ?? this.timeout,
    );
    return (await parseTerminalJsonObject(response, "recommendation")) as unknown as Recommendation;
  }

  /**
   * List available models.
   *
   * @returns Array of model information
   */
  async listModels(): Promise<ModelInfo[]> {
    const response = await this.requestJson("/v1/models", "GET");

    // Wire format response: {"models": [...]}
    const { models } = await parseTerminalJsonObject(response, "models");
    if (!Array.isArray(models) || !models.every(isWireObject)) {
      throw malformedReply("models", "models is not a list of objects", response);
    }

    return (models as unknown as WireModelInfo[]).map(toModelInfo);
  }

  /**
   * Get details for a specific model.
   *
   * Returns model metadata including dimensions, supported inputs/outputs,
   * lifecycle state, profiles, and capabilities. This is a lightweight call
   * that reads from model config — it does not load the model or trigger
   * inference.
   *
   * @param name - Model name (e.g., "BAAI/bge-m3")
   * @returns Model information
   */
  async getModel(name: string): Promise<ModelInfo> {
    const response = await this.requestJson(`/v1/models/${modelSegment(name)}`, "GET");

    const data = await parseTerminalJsonObject(response, "model");

    return toModelInfo(data as unknown as WireModelInfo);
  }

  /**
   * Stream real-time status updates from a worker or gateway.
   *
   * @param mode - "cluster" uses gateway /ws/cluster-status, "worker" uses /ws/status.
   *               "auto" detects the endpoint via /health.
   */
  async *watch(mode: "auto" | "cluster" | "worker" = "auto"): AsyncGenerator<StatusMessage> {
    const endpoint = mode === "auto" ? await this.detectEndpointType() : mode;
    const path = endpoint === "cluster" ? "/ws/cluster-status" : "/ws/status";
    const wsUrl = this.buildWsUrl(path);
    const ws = this.createWebSocket(wsUrl);

    const queue: StatusMessage[] = [];
    let wake: (() => void) | null = null;
    let closed = false;
    let failure: SIEConnectionError | undefined;

    const notify = () => {
      wake?.();
      wake = null;
    };

    const fail = (error: SIEConnectionError) => {
      failure ??= error;
      notify();
    };

    const parseMessage = (data: unknown): StatusMessage => {
      if (typeof data === "string") {
        return JSON.parse(data) as StatusMessage;
      }
      if (data instanceof ArrayBuffer) {
        return JSON.parse(new TextDecoder().decode(new Uint8Array(data))) as StatusMessage;
      }
      if (data instanceof Uint8Array) {
        return JSON.parse(new TextDecoder().decode(data)) as StatusMessage;
      }
      throw new Error("Unsupported WebSocket message type");
    };

    let open = false;
    const openTimer = setTimeout(
      () =>
        fail(
          new SIEConnectionError(`WebSocket connection timeout after ${this.timeout}ms`, "timeout"),
        ),
      this.timeout,
    );
    ws.addEventListener("open", () => {
      open = true;
      clearTimeout(openTimer);
      notify();
    });

    ws.addEventListener("error", (event) => {
      // Node names the cause; a browser does not.
      const cause = (event as Event & { error?: unknown }).error;
      const detail = cause === undefined ? "no reason given" : describeFetchError(cause);
      fail(
        new SIEConnectionError(
          `WebSocket connection failed (${detail})`,
          open ? "other" : "connect",
        ),
      );
    });

    ws.addEventListener("message", (event) => {
      try {
        queue.push(parseMessage(event.data));
        notify();
      } catch {
        fail(new SIEConnectionError("Undecodable WebSocket status message", "other"));
      }
    });

    ws.addEventListener("close", (event) => {
      closed = true;
      if (!open) {
        fail(new SIEConnectionError("WebSocket closed before it opened", "connect"));
      } else if (event.code === 1006) {
        // No close frame came. Node 22 sends no error event for that.
        fail(new SIEConnectionError("WebSocket connection lost", "other"));
      }
      notify();
    });

    try {
      while (true) {
        const next = queue.shift();
        if (next) {
          yield next;
        } else if (failure) {
          throw failure;
        } else if (closed) {
          return;
        } else {
          await new Promise<void>((resolve) => {
            wake = resolve;
          });
        }
      }
    } finally {
      clearTimeout(openTimer);
      ws.close();
    }
  }

  /**
   * Score items against a query using a reranker model.
   *
   * @param model - Model name (e.g., "BAAI/bge-reranker-v2-m3")
   * @param query - Query item
   * @param items - Items to score against the query
   * @param options - Score options
   * @returns Score result with sorted scores
   *
   * @example
   * ```typescript
   * const result = await client.score(
   *   "BAAI/bge-reranker-v2-m3",
   *   { text: "What is machine learning?" },
   *   [
   *     { id: "doc-1", text: "Machine learning is..." },
   *     { id: "doc-2", text: "Python is..." },
   *   ],
   * );
   *
   * // Scores are sorted by relevance (descending)
   * console.log(result.scores[0].itemId); // most relevant
   * ```
   */
  /**
   * Generate text from a prompt (walking-skeleton SDK surface).
   *
   * Returns the aggregated outcome: the worker streams to the gateway,
   * the gateway aggregates, and the SDK returns the assembled result
   * plus SIE-native timing metadata (TTFT, TPOT, attempt id). To
   * consume chunks as they arrive, use {@link streamGenerate} instead.
   * Text-only prompts are raw continuation input, passed unchanged without
   * the model's chat template or its enable_thinking/guardian_config settings.
   * Use {@link chatCompletions} with messages for chat, instruction-based
   * structured output, and guard checks. Image-bearing native requests render
   * the prompt and images as one user turn through the model's template.
   *
   * @example
   * ```typescript
   * const result = await client.generate(
   *   "Qwen/Qwen3-4B-Instruct-2507",
   *   "Write a haiku about the sea.",
   *   { maxNewTokens: 64, temperature: 0.7 },
   * );
   * console.log(result.text);
   * console.log(`TTFT: ${result.ttftMs}ms`);
   * ```
   */
  async generate(model: string, prompt: string, options: GenerateOptions): Promise<GenerateResult> {
    const body: Record<string, unknown> = {
      prompt,
      max_new_tokens: options.maxNewTokens,
    };
    if (options.images !== undefined) {
      body.images = await generationImagesForWire(options.images);
    }
    applyGenerateOptions(body, options);

    const { pool, gpu } = this.parseGpuParam(options.gpu);
    const headers: Record<string, string> = {
      Accept: "application/json",
      "Content-Type": JSON_CONTENT_TYPE,
      [SDK_VERSION_HEADER]: SDK_VERSION,
    };
    if (pool) headers["X-SIE-Pool"] = pool;
    if (gpu) headers["X-SIE-MACHINE-PROFILE"] = gpu;
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    if (this.remote) headers[REMOTE_HEADER] = this.remote;

    const safeModel = model.replaceAll("/", "__");
    const url = `${this.baseUrl}/v1/generate/${modelSegment(safeModel)}`;
    const waitForCapacity = options.waitForCapacity ?? this.defaultWaitForCapacity;

    const response = await this.generationPost(url, body, headers, options.timeoutMs, {
      model,
      gpu,
      waitForCapacity,
      provisionTimeoutMs: this.provisionTimeout,
    });

    const data = await parseTerminalJsonObject(response, "generate");
    const result = parseGenerateResult(data);
    attachRequestMetadata([result], response.headers, data);
    return result;
  }

  /**
   * A non-streaming generation POST with the shared provisioning retry loop.
   *
   * `generate()`, `chatCompletions()` and `responses()` are non-idempotent and
   * carry no dedup key, so a request that may have reached the server is never
   * sent again: a lost connection, a cut body and a timeout are terminal. A
   * refused connection sent nothing and is retried under `waitForCapacity`, as
   * are the pre-execution capacity signals (see {@link withProvisioningRetry}).
   */
  private generationPost(
    url: string,
    body: unknown,
    headers: Record<string, string>,
    timeoutMs: number | undefined,
    provisioning: ProvisioningOptions,
  ): Promise<Response> {
    const attemptTimeoutMs = checkedTimeout(timeoutMs ?? this.timeout);
    const payload = jsonText(body);
    return withProvisioningRetry(
      (startTime) =>
        this.postAndFollow(url, payload, headers, {
          timeoutMs: attemptTimeoutMs,
          budgetEnd: startTime + provisioning.provisionTimeoutMs,
          patient: true,
          retryRefused: provisioning.waitForCapacity,
        }),
      provisioning,
    );
  }

  /** Say once per call that a connection failed and is tried again. */
  private warnConnectRetry(error: unknown, budgetMs: number): void {
    const detail = describeFetchError(error);
    console.warn(
      `[SIE SDK] Connection to ${urlOriginForLogging(this.baseUrl)} failed (${detail}); ` +
        `retrying for up to ${budgetMs}ms`,
    );
  }

  /**
   * Run `send` again while every address refuses the connection, until
   * `budgetEnd`. Rejects with the raw `fetch` error, or with an `AbortError`
   * when `signal` fires during a wait.
   */
  private async sendUntilConnected(
    send: () => Promise<Response>,
    budgetEnd: number,
    signal?: AbortSignal,
  ): Promise<Response> {
    let warned = false;
    while (true) {
      try {
        return await send();
      } catch (error) {
        const remaining = budgetEnd - Date.now();
        if (remaining <= 0 || !isConnectionRefused(error)) throw error;
        if (!warned) this.warnConnectRetry(error, remaining);
        warned = true;
        const delay = Math.min(applyRetryJitter(DEFAULT_RETRY_DELAY), remaining);
        if (signal === undefined) await sleep(delay);
        else if (await abortableSleep(delay, signal)) throw signal.reason;
      }
    }
  }

  /**
   * POST, then fetch the result when the server answers with a Modal
   * continuation. The POST is never sent again after an answer. `accepted`
   * says that the response came through a continuation, so it answers a request
   * the server had already accepted.
   *
   * Each hop has its own `timeoutMs`. No continuation is fetched past
   * `budgetEnd`, or, for a `patient` request, past one `timeoutMs` after the
   * later of `budgetEnd` and the first 303.
   */
  private async postAndFollow(
    url: string,
    payload: RequestInit["body"],
    headers: Record<string, string>,
    options: {
      timeoutMs: number;
      budgetEnd: number;
      patient: boolean;
      retryRefused?: boolean;
      gpu?: string;
    },
  ): Promise<{ response: Response; accepted: boolean }> {
    const { timeoutMs, budgetEnd, patient, retryRefused, gpu } = options;
    const post = () =>
      fetchBuffered(url, { method: "POST", headers, body: payload, redirect: "manual" }, timeoutMs);
    let response: Response;
    try {
      response = await (retryRefused ? this.sendUntilConnected(post, budgetEnd) : post());
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") {
        throw new SIEConnectionError(`Request timeout after ${timeoutMs}ms`, "timeout");
      }
      if (error instanceof TypeError) throw connectionErrorFromFetchTypeError(error);
      throw error;
    }

    const answeredAt = Date.now();
    const deadline = patient ? Math.max(budgetEnd, answeredAt) + timeoutMs : budgetEnd;
    for (let hop = 0; hop < MODAL_CONTINUATION_MAX_HOPS; hop += 1) {
      const continuationUrl = modalContinuationUrl(this.baseUrl, response);
      if (!continuationUrl) return { response, accepted: hop > 0 };
      const remaining = deadline - Date.now();
      if (remaining <= 0) {
        throw new ProvisioningError(
          "Provisioning timeout while the request result was still in flight",
          gpu,
        );
      }
      const hopTimeoutMs = Math.min(timeoutMs, remaining);
      try {
        response = await fetchBuffered(
          continuationUrl,
          { method: "GET", headers, redirect: "manual" },
          hopTimeoutMs,
        );
      } catch (error) {
        if (error instanceof Error && error.name === "AbortError") {
          throw new SIEConnectionError(`Request timeout after ${hopTimeoutMs}ms`, "timeout");
        }
        if (error instanceof TypeError) {
          const detail = describeFetchError(error);
          throw new SIEConnectionError(
            `Failed to retrieve the in-flight request result (${detail})`,
            "other",
          );
        }
        throw error;
      }
    }
    if (modalContinuationUrl(this.baseUrl, response)) {
      throw new ProvisioningError(
        `Provisioning result remained in flight after ${MODAL_CONTINUATION_MAX_HOPS} continuation hops`,
        gpu,
      );
    }
    return { response, accepted: true };
  }

  /**
   * Non-streaming chat-completion call against `/v1/chat/completions`.
   *
   * This is the OpenAI-compatible surface. The request body is forwarded
   * verbatim as JSON, so any field documented at
   * <https://platform.openai.com/docs/api-reference/chat/create> can be set;
   * the gateway will reject fields it does not yet support with
   * `400 unsupported_field`. SIE-native routing hints (`routing_key`,
   * `prompt_cache_key`) are part of the same request shape.
   *
   * Error semantics mirror `generate()`: 4xx → `RequestError`, 5xx →
   * `ServerError` (or the more specific `ModelLoadFailedError` for 502
   * `MODEL_LOAD_FAILED`), connection / timeout failures →
   * `SIEConnectionError`.
   *
   * If `req.stream === true`, this method throws `RequestError` immediately —
   * use {@link streamChatCompletions} instead. We do not auto-route because
   * the return type is fundamentally different (`Promise` vs
   * `AsyncGenerator`) and silently flipping would mis-type the call site.
   *
   * @example
   * ```typescript
   * const reply = await client.chatCompletions({
   *   model: "Qwen/Qwen3-4B-Instruct-2507",
   *   messages: [{ role: "user", content: "Write a haiku about the sea." }],
   *   max_completion_tokens: 64,
   * });
   * console.log(reply.choices[0]?.message.content);
   * ```
   */
  async chatCompletions(
    req: ChatCompletionRequest,
    options: ChatCompletionOptions = {},
  ): Promise<ChatCompletion> {
    validateLoraSelectors({ lora_adapter: req.lora_adapter });
    if (req.stream === true) {
      throw new RequestError(
        "chatCompletions() cannot be used with stream:true — use streamChatCompletions() instead.",
        "invalid_request",
        400,
      );
    }
    if (req.seed !== undefined) {
      validateGenerationSeed(req.seed);
    }

    const body = { ...req, stream: false };
    const url = `${this.baseUrl}/v1/chat/completions`;
    const headers = this.buildChatHeaders("application/json");
    const waitForCapacity = options.waitForCapacity ?? this.defaultWaitForCapacity;
    const provisionTimeoutMs = options.provisionTimeoutMs ?? this.provisionTimeout;

    // H1: pre-execution capacity signals (503 PROVISIONING /
    // MODEL_LOADING) MUST be handled by the shared provisioning loop.
    // The loop also surfaces `ProvisioningError` when the caller opted out
    // (`waitForCapacity: false`) or the provision budget is exhausted,
    // matching `generate()`.
    const response = await this.generationPost(url, body, headers, options.timeoutMs, {
      model: req.model,
      gpu: undefined,
      waitForCapacity,
      provisionTimeoutMs,
    });

    this.checkServerVersion(response);

    const data = (await parseTerminalJsonObject(
      response,
      "chat.completion",
    )) as unknown as ChatCompletion;
    attachRequestMetadata([data], response.headers, data);
    return data;
  }

  /**
   * Streaming chat-completion call against `/v1/chat/completions` with
   * `Accept: text/event-stream`.
   *
   * Yields `ChatCompletionChunk` events in the order the gateway emits them.
   * The terminal chunk carries `finish_reason`; if
   * `req.stream_options.include_usage === true`, a final usage-only chunk
   * (`choices: []`, populated `usage`) follows it. The generator completes
   * cleanly on the `data: [DONE]` sentinel.
   *
   * Error semantics:
   *
   *   - HTTP 4xx / 5xx **before** the stream opens → throws `RequestError` /
   *     `ServerError` (same as {@link chatCompletions}).
   *   - A chunk containing `error: { ... }` mid-stream → throws
   *     {@link SIEStreamError}. The error chunk is consumed, never yielded.
   *   - `signal.abort()` mid-stream → the generator throws
   *     `SIEConnectionError` and releases the underlying reader, which
   *     fires `StreamCancelGuard` on the gateway side.
   *   - EOF before `[DONE]` or all requested choices finish → throws
   *     `SIEConnectionError`. The request is never replayed.
   *
   * `req.stream` is set to `true` automatically; any existing value is
   * overwritten. We do not validate `req.stream === false` because the
   * call-site intent is unambiguous.
   *
   * @param req     The chat-completion request. See {@link ChatCompletionRequest}.
   * @param signal  Optional `AbortSignal` for cooperative cancellation.
   *
   * @example
   * ```typescript
   * const controller = new AbortController();
   * try {
   *   for await (const chunk of client.streamChatCompletions(
   *     {
   *       model: "Qwen/Qwen3-4B-Instruct-2507",
   *       messages: [{ role: "user", content: "Count to ten." }],
   *       stream_options: { include_usage: true },
   *     },
   *     controller.signal,
   *   )) {
   *     process.stdout.write(chunk.choices[0]?.delta.content ?? "");
   *   }
   * } catch (err) {
   *   if (err instanceof SIEStreamError) {
   *     console.error(`mid-stream error: ${err.code} — ${err.message}`);
   *   } else throw err;
   * }
   * ```
   */
  async *streamChatCompletions(
    req: ChatCompletionRequest,
    signal?: AbortSignal,
  ): AsyncGenerator<ChatCompletionChunk, void, undefined> {
    validateLoraSelectors({ lora_adapter: req.lora_adapter });
    if (req.seed !== undefined) {
      validateGenerationSeed(req.seed);
    }
    const body = { ...req, stream: true };
    const url = `${this.baseUrl}/v1/chat/completions`;
    yield* this.consumeSseStream<ChatCompletionChunk>(
      url,
      body,
      req.model,
      signal,
      (chunk) => extractChatChunkError(chunk),
      new SSECompletion(req.n ?? 1),
    );
  }

  /**
   * Non-streaming OpenAI-compatible Responses call against `/v1/responses`.
   *
   * The gateway serves Responses statelessly as a translation onto chat
   * completions: send the whole conversation in `req.input` every turn,
   * including earlier output items and the tool results that answer them.
   * Retry and error semantics match {@link chatCompletions}, and like it this
   * method throws `RequestError` immediately when `req.stream === true` — use
   * {@link streamResponses} instead.
   *
   * @example
   * ```typescript
   * const result = await client.responses({
   *   model: "Qwen/Qwen3-4B-Instruct-2507",
   *   instructions: "Answer in one sentence.",
   *   input: "Why is the sea salty?",
   *   max_output_tokens: 64,
   * });
   * for (const item of result.output) {
   *   if (item.type === "message") console.log(item.content[0]?.text);
   * }
   * ```
   */
  async responses(
    req: ResponseRequest,
    options: ChatCompletionOptions = {},
  ): Promise<ResponseResult> {
    if (req.stream === true) {
      throw new RequestError(
        "responses() cannot be used with stream:true — use streamResponses() instead.",
        "invalid_request",
        400,
      );
    }
    if (req.seed !== undefined) {
      validateGenerationSeed(req.seed);
    }

    const body = { ...req, stream: false };
    const url = `${this.baseUrl}/v1/responses`;
    const headers = this.buildChatHeaders("application/json");
    const waitForCapacity = options.waitForCapacity ?? this.defaultWaitForCapacity;
    const provisionTimeoutMs = options.provisionTimeoutMs ?? this.provisionTimeout;
    const response = await this.generationPost(url, body, headers, options.timeoutMs, {
      model: req.model,
      gpu: undefined,
      waitForCapacity,
      provisionTimeoutMs,
    });

    this.checkServerVersion(response);

    const data = (await parseTerminalJsonObject(response, "response")) as unknown as ResponseResult;
    attachRequestMetadata([data], response.headers, data);
    return data;
  }

  /**
   * Streaming OpenAI-compatible Responses call against `/v1/responses` with
   * `Accept: text/event-stream`.
   *
   * Yields `ResponseStreamEvent` events in `sequence_number` order:
   * `response.created` and `response.in_progress`, then output item, content
   * part, text delta and tool call argument events, and finally
   * `response.completed` or `response.incomplete` carrying the whole result
   * with `usage`. Error semantics match {@link streamChatCompletions}: a
   * `response.failed` event or an error event throws {@link SIEStreamError}
   * and is never yielded, and EOF before a terminal event throws
   * `SIEConnectionError`. `req.stream` is set to `true` automatically.
   *
   * @example
   * ```typescript
   * for await (const event of client.streamResponses({
   *   model: "Qwen/Qwen3-4B-Instruct-2507",
   *   input: "Count to ten.",
   * })) {
   *   if (event.type === "response.output_text.delta") process.stdout.write(event.delta);
   * }
   * ```
   */
  async *streamResponses(
    req: ResponseRequest,
    signal?: AbortSignal,
  ): AsyncGenerator<ResponseStreamEvent, void, undefined> {
    if (req.seed !== undefined) {
      validateGenerationSeed(req.seed);
    }
    const body = { ...req, stream: true };
    const url = `${this.baseUrl}/v1/responses`;
    yield* this.consumeSseStream<ResponseStreamEvent>(
      url,
      body,
      req.model,
      signal,
      (event) => extractResponseEventError(event),
      new SSECompletion(undefined, true),
    );
  }

  /**
   * Streaming companion to {@link generate} — opens an SSE connection to
   * `/v1/generate/{model}` with `stream: true` and yields the SIE-native
   * chunk shape documented in
   * `packages/sie_gateway/src/handlers/sse.rs::build_generate_chunk_event`.
   *
   * Delta chunks may carry text, log probabilities, or both; callers must not
   * assume every non-terminal event has a non-empty `text_delta`. The terminal
   * chunk has `done: true`, `finish_reason`, and (typically) `usage` +
   * `ttft_ms`. The generator completes on the `data: [DONE]` sentinel.
   *
   * Error semantics match {@link streamChatCompletions}: pre-stream HTTP
   * errors throw normally, mid-stream `error` chunks throw
   * {@link SIEStreamError}. EOF before `[DONE]` or `done: true` throws
   * `SIEConnectionError` without replaying the request.
   *
   * @example
   * ```typescript
   * for await (const chunk of client.streamGenerate(
   *   "Qwen/Qwen3-4B-Instruct-2507",
   *   "Write a haiku.",
   *   { maxNewTokens: 64, temperature: 0.7 },
   * )) {
   *   process.stdout.write(chunk.text_delta);
   *   if (chunk.done) console.log(`\nTTFT: ${chunk.ttft_ms}ms`);
   * }
   * ```
   */
  async *streamGenerate(
    model: string,
    prompt: string,
    options: StreamGenerateOptions,
    signal?: AbortSignal,
  ): AsyncGenerator<GenerateChunk, void, undefined> {
    const body: Record<string, unknown> = {
      prompt,
      max_new_tokens: options.maxNewTokens,
      stream: true,
    };
    if (options.images !== undefined) {
      body.images = await generationImagesForWire(options.images);
    }
    applyGenerateOptions(body, options);
    if (options.logprobs !== undefined) body.logprobs = options.logprobs;
    if (options.topLogprobs !== undefined) {
      body.top_logprobs = options.topLogprobs;
      body.logprobs = true;
    }

    const safeModel = model.replaceAll("/", "__");
    const url = `${this.baseUrl}/v1/generate/${modelSegment(safeModel)}`;

    // Routing headers (parallel to generate()) — pool / gpu are passed
    // here even though the SSE handler also reads them from the body
    // for some endpoints, because the gateway looks at headers first.
    const { pool, gpu } = this.parseGpuParam(options.gpu);
    const waitForCapacity = options.waitForCapacity ?? this.defaultWaitForCapacity;
    yield* this.consumeSseStream<GenerateChunk>(
      url,
      body,
      model,
      signal,
      (chunk) => extractGenerateChunkError(chunk),
      new SSECompletion(),
      { pool, gpu },
      { waitForCapacity, timeoutMs: options.timeoutMs },
    );
  }

  /**
   * Shared SSE consumption helper for the streaming methods.
   *
   * Performs a pre-stream provisioning retry loop (honoring
   * `waitForCapacity`/`provisionTimeout`), surfaces pre-stream errors via
   * {@link handleError} (so callers see the same `RequestError` /
   * `ServerError` hierarchy as the non-streaming endpoints), then iterates
   * the SSE payloads via {@link parseSseStream}. Each payload is JSON-parsed;
   * if the consumer-supplied `extractError` returns an `SIEStreamError`, the
   * generator throws it instead of yielding the chunk.
   *
   * Retry policy mirrors {@link generate}: a refused connection and the
   * explicit SAFE pre-execution refusals of `generationRetryDelay` are
   * retried while the provision budget remains, whether a refusal is an HTTP
   * status or the first event of the stream; a `504` is post-publish and
   * therefore terminal. Once a chunk was yielded we never retry (the call is
   * non-idempotent; a mid-stream failure must not re-issue generation).
   *
   * @internal
   */
  private async *consumeSseStream<T>(
    url: string,
    body: unknown,
    model: string,
    signal: AbortSignal | undefined,
    extractError: (chunk: T) => SIEStreamError | null,
    completion: SSECompletion,
    routing?: { pool?: string; gpu?: string },
    provisioning?: { waitForCapacity?: boolean; timeoutMs?: number },
  ): AsyncGenerator<T, void, undefined> {
    const headers = this.buildChatHeaders("text/event-stream");
    if (routing?.pool) headers["X-SIE-Pool"] = routing.pool;
    if (routing?.gpu) headers["X-SIE-MACHINE-PROFILE"] = routing.gpu;
    const waitForCapacity = provisioning?.waitForCapacity ?? this.defaultWaitForCapacity;
    const preStreamTimeoutMs = checkedTimeout(provisioning?.timeoutMs ?? this.timeout);
    const gpu = routing?.gpu;
    const payload = jsonText(body);

    // Compose the caller's signal with our internal timeout-controller so
    // both can cancel the fetch. We use a fresh controller per call so
    // multiple concurrent streams don't share state.
    const controller = new AbortController();
    const onCallerAbort = () => controller.abort();
    if (signal) {
      if (signal.aborted) {
        throw new SIEConnectionError("Stream aborted before request", "other");
      }
      signal.addEventListener("abort", onCallerAbort, { once: true });
    }

    try {
      const retry: GenerationRetryState = { startTime: Date.now(), oomRetries: 0 };

      // Open the stream again on explicit SAFE pre-execution refusals only,
      // parallel to `generate()`. The loop ends by returning or by throwing.
      while (true) {
        if (signal?.aborted) {
          throw new SIEConnectionError("Stream aborted before request", "other");
        }
        const response = await this.openStream(url, payload, headers, {
          controller,
          signal,
          timeoutMs: preStreamTimeoutMs,
          refusedRetryEnd: waitForCapacity ? retry.startTime + this.provisionTimeout : undefined,
        });

        let refusal: Response | undefined;
        if (response.status === 200) {
          this.checkServerVersion(response);
          if (!response.body) {
            throw new RequestError("Streaming response has no body");
          }
          let yielded = false;
          const reader = response.body.getReader();
          const events = parseSseStream(reader, signal ?? controller.signal, completion);
          for await (const event of events) {
            let chunk: T;
            try {
              chunk = JSON.parse(event) as T;
            } catch (err) {
              throw new RequestError(
                `Failed to parse SSE chunk as JSON (${err instanceof Error ? err.name : typeof err})`,
              );
            }
            const streamErr = extractError(chunk);
            if (streamErr) {
              if (yielded || !FIRST_EVENT_REFUSAL_CODES.has(streamErr.code)) throw streamErr;
              refusal = refusalFromFirstEvent(streamErr);
              break;
            }
            completion.observe(chunk);
            yielded = true;
            yield chunk;
          }
          if (!refusal) {
            completion.requireComplete();
            return;
          }
        }

        const delay = await generationRetryDelay(
          refusal ?? response,
          { model, gpu, waitForCapacity, provisionTimeoutMs: this.provisionTimeout },
          retry,
        );
        // Abortable: a long Retry-After sleep must yield promptly if the
        // caller aborts, not wait out the full delay before the next attempt.
        if (await abortableSleep(delay, controller.signal)) {
          throw new SIEConnectionError("Stream aborted while provisioning", "other");
        }
      }
    } finally {
      if (signal) signal.removeEventListener("abort", onCallerAbort);
    }
  }

  /**
   * One attempt to open a stream. A status other than 200 comes back with its
   * body already read.
   *
   * The timeout covers the time until the stream opens only: once the body
   * flows, the gateway's own inter-chunk timeouts apply, so a long generation
   * is not cut.
   */
  private async openStream(
    url: string,
    payload: string,
    headers: Record<string, string>,
    options: {
      controller: AbortController;
      signal: AbortSignal | undefined;
      timeoutMs: number;
      refusedRetryEnd: number | undefined;
    },
  ): Promise<Response> {
    const { controller, signal, timeoutMs, refusedRetryEnd } = options;
    const post = async (): Promise<Response> => {
      const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const response = await fetch(url, {
          method: "POST",
          headers,
          body: payload,
          signal: controller.signal,
          redirect: "manual",
        });
        requireVisibleManualRedirect(response);
        return response.status === 200
          ? response
          : await bufferResponse(response, controller.signal);
      } finally {
        clearTimeout(timeoutId);
      }
    };
    try {
      return await (refusedRetryEnd === undefined
        ? post()
        : this.sendUntilConnected(post, refusedRetryEnd, controller.signal));
    } catch (error) {
      if (signal?.aborted) {
        throw new SIEConnectionError("Stream aborted before response", "other");
      }
      if (error instanceof Error && error.name === "AbortError") {
        throw new SIEConnectionError(`Stream open timeout after ${timeoutMs}ms`, "timeout");
      }
      if (error instanceof TypeError) {
        throw connectionErrorFromFetchTypeError(error);
      }
      throw error;
    }
  }

  /**
   * Build the standard JSON header set for the chat-completions surface.
   * Pulled out so both the streaming and non-streaming paths agree on
   * auth / version / content-type wiring.
   */
  private buildChatHeaders(
    accept: "application/json" | "text/event-stream",
  ): Record<string, string> {
    const headers: Record<string, string> = {
      Accept: accept,
      "Content-Type": JSON_CONTENT_TYPE,
      [SDK_VERSION_HEADER]: SDK_VERSION,
    };
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    if (this.remote) headers[REMOTE_HEADER] = this.remote;
    return headers;
  }

  async score(
    model: string,
    query: Item,
    items: Item[],
    options: ScoreOptions = {},
  ): Promise<ScoreResult> {
    const adapterOptions = normalizeLoraOptions(options.adapterOptions);
    const queryForWire = await itemImagesForWire(query);
    const itemsForWire = await itemsImagesForWire(items);

    // Build request body
    const body: Record<string, unknown> = {
      query: queryForWire,
      items: itemsForWire,
    };
    if (options.instruction !== undefined) {
      body.instruction = options.instruction;
    }
    if (adapterOptions !== undefined) {
      body.options = adapterOptions;
    }

    const waitForCapacity = options.waitForCapacity ?? this.defaultWaitForCapacity;
    const { pool, gpu } = this.parseGpuParam(options.gpu);

    const response = await this.requestWithRetry(
      `/v1/score/${modelSegment(model)}`,
      body,
      pool,
      gpu,
      waitForCapacity,
      model,
    );

    // Wire format response matches ScoreResult structure
    const data = await parseTerminalMsgpackObject(response, "score", "scores");

    const result = parseScoreResult(data);
    validateBatchResultCount(
      result.scores.map(({ itemId }) => ({ id: itemId })),
      itemsForWire,
      model,
      "score",
      parseRequestMetadata(response.headers),
    );
    attachRequestMetadata([result], response.headers, data);
    return result;
  }

  /**
   * Answer typed questions about one state (System One).
   *
   * Answers `noul` (yes/no), `choice` (pick one) and `score` (ordinal)
   * questions about a text, a JSON object, or a list of conversation turns with
   * a decision model, in the response shape of SIE's System One-compatible
   * `POST /v1/systemone`. It runs as one `extract` call, so it waits for
   * capacity and model loading like `extract`. A state or question set that
   * does not fit the model's window throws `RequestError` instead of being
   * truncated.
   *
   * @example
   * ```typescript
   * const result = await client.systemOne(
   *   "fastino/GLiNER2.5-Decide",
   *   "I was charged twice. Please fix this ASAP.",
   *   { spam: { type: "noul", instructions: "Is this spam?" } },
   * );
   * console.log(result.answers.spam?.noul);
   * ```
   */
  async systemOne(
    model: string,
    state: SystemOneState,
    questions: Record<string, unknown>,
    options: SystemOneOptions = {},
  ): Promise<SystemOneResult> {
    const { item, outputSchema } = systemOneRequest(state, questions);
    const result = await this.extract(model, item, {
      outputSchema,
      gpu: options.gpu,
      waitForCapacity: options.waitForCapacity,
      adapterOptions: { ...(options.adapterOptions ?? {}), ...SYSTEM_ONE_OPTIONS },
    });
    return systemOneResult(model, result, outputSchema);
  }

  /**
   * Answer typed questions about one text or many (`POST /v1/decisions`).
   *
   * A free-question model reads each question's `instructions`. A
   * fixed-question model answers its own labels: a question then needs only
   * `type` and `name`, and omitted `questions` mean every label that applies.
   * Only a fixed-question model takes `inputs`; an input it could not read has
   * an `error` in its entry and does not fail the others.
   *
   * Scoring is idempotent, so retries follow `extract`.
   *
   * @example
   * ```typescript
   * const batch = await client.decisions({
   *   model: "acme/policy-classifier",
   *   inputs: [{ input: "Buy cheap watches now!" }, { input: "See you at noon." }],
   *   questions: [{ type: "predicate", name: "spam" }],
   * });
   * for (const entry of batch.results) {
   *   console.log(entry.error?.code ?? entry.answers?.[0]);
   * }
   * ```
   */
  async decisions(req: DecisionRequest, options?: DecisionOptions): Promise<DecisionResult>;
  async decisions(
    req: DecisionBatchRequest,
    options?: DecisionOptions,
  ): Promise<DecisionBatchResult>;
  async decisions(
    req: DecisionRequest | DecisionBatchRequest,
    options: DecisionOptions = {},
  ): Promise<DecisionResult | DecisionBatchResult> {
    checkDecisionsRequest(req);
    validateLoraSelectors({ lora_adapter: req.lora_adapter });
    // The caller can change its list during the request.
    const inputs = req.inputs?.slice();
    const { pool, gpu } = this.parseGpuParam(options.gpu);
    const response = await this.requestWithRetry(
      "/v1/decisions",
      inputs ? { ...req, inputs } : req,
      pool,
      gpu,
      options.waitForCapacity ?? this.defaultWaitForCapacity,
      req.model,
      JSON_CONTENT_TYPE,
    );
    const data = await parseTerminalJsonObject(response, "decisions");
    checkDecisionsResponse(data, inputs, parseRequestMetadata(response.headers, data));
    const result = data as unknown as DecisionResult | DecisionBatchResult;
    attachRequestMetadata([result], response.headers, data);
    return result;
  }

  /**
   * Extract entities or structured data from a single item.
   *
   * @param model - Model name (e.g., "urchade/gliner_multi-v2.1")
   * @param item - Item to extract from
   * @param options - Extract options: labels, output schema, instruction
   * @returns Extract result
   */
  async extract(model: string, item: ExtractItem, options?: ExtractOptions): Promise<ExtractResult>;

  /**
   * Extract entities or structured data from multiple items.
   *
   * @param model - Model name (e.g., "urchade/gliner_multi-v2.1")
   * @param items - Items to extract from
   * @param options - Extract options: labels, output schema, instruction
   * @returns Array of extract results in same order as input
   */
  async extract(
    model: string,
    items: ExtractItem[],
    options?: ExtractOptions,
  ): Promise<ExtractResult[]>;

  /**
   * Extract entities or structured data from one or more items.
   *
   * `options` may be omitted for models that take no labels, such as OCR,
   * document parsing and speech to text.
   *
   * @example
   * ```typescript
   * const result = await client.extract(
   *   "urchade/gliner_multi-v2.1",
   *   { text: "Apple was founded by Steve Jobs." },
   *   { labels: ["person", "organization"] },
   * );
   *
   * for (const entity of result.entities) {
   *   console.log(`${entity.text} (${entity.label})`);
   * }
   * // Output:
   * // Apple (organization)
   * // Steve Jobs (person)
   * ```
   */
  async extract(
    model: string,
    items: ExtractItem | ExtractItem[],
    options: ExtractOptions = {},
  ): Promise<ExtractResult | ExtractResult[]> {
    const isSingleItem = !Array.isArray(items);
    const itemsArray = isSingleItem ? [items] : items;
    const itemsForWire = await itemsForExtractWire(itemsArray);

    // Build request body
    const body: Record<string, unknown> = {
      items: itemsForWire,
    };

    // Add params if any are specified
    const params: Record<string, unknown> = {};
    if (options.labels !== undefined) {
      params.labels = options.labels;
    }
    if (options.outputSchema !== undefined) {
      params.output_schema = options.outputSchema;
    }
    if (options.instruction !== undefined) {
      params.instruction = options.instruction;
    }
    // `threshold` is a runtime option: the server reads it from
    // `params.options` and ignores a `params.threshold` member.
    const extractOptions = runtimeOptions(options.adapterOptions, {
      threshold: options.threshold,
    });
    if (extractOptions !== undefined) {
      params.options = extractOptions;
    }
    if (Object.keys(params).length > 0) {
      body.params = params;
    }

    const waitForCapacity = options.waitForCapacity ?? this.defaultWaitForCapacity;
    const { pool, gpu } = this.parseGpuParam(options.gpu);

    const response = await this.requestWithRetry(
      `/v1/extract/${modelSegment(model)}`,
      body,
      pool,
      gpu,
      waitForCapacity,
      model,
    );

    // Wire format response: {"model": "...", "items": [...]}
    const data = await parseTerminalMsgpackObject(response, "extract", "items");

    // Header metadata only, as for other malformed terminal bodies: nothing
    // from a malformed body reaches the error.
    const results = parseExtractResults(data.items, {
      statusCode: response.status,
      request: parseRequestMetadata(response.headers),
    });
    if (typeof data.model === "string" && data.model) {
      for (const result of results) result.model = data.model;
    }
    attachRequestMetadata(results, response.headers, data);
    // Same positional contract as encode: `results[0]` below and index-based
    // reassembly in batch callers both assume one result per input, and the
    // queue path drops failed items from a 200 body.
    validateBatchResultCount(
      results,
      itemsForWire,
      model,
      "extract",
      parseRequestMetadata(response.headers),
    );

    if (isSingleItem) {
      const first = results[0];
      if (!first) {
        throw new Error("No results returned from extract");
      }
      return first;
    }
    return results;
  }

  /**
   * Close the client and cleanup resources.
   *
   * Stops pool lease renewal timers. Note that pools are not deleted
   * automatically - they are garbage collected by the gateway after inactivity.
   * This allows pool reuse if the client reconnects.
   */
  async close(): Promise<void> {
    // Stop all pool lease renewal timers and cancel in-flight renewals
    for (const [, poolState] of this.pools) {
      if (poolState.timeoutId !== null) {
        clearTimeout(poolState.timeoutId);
      }
      poolState.abortController.abort();
    }
    this.pools.clear();
  }

  /**
   * Create or update a resource pool for isolated capacity.
   *
   * Pools provide logical capacity isolation. By default they draw from the
   * cluster's `default` Helm/NATS queue; pass `queuePool` only when the cluster
   * has a dedicated physical worker queue declared under
   * `queueRouting.staticQueuePools` for this workload.
   *
   * @param name - Pool name (used in GPU param as "poolName/machineProfile")
   * @param gpus - Optional machine profile requirements for pool readiness, e.g., { "l4": 2, "l4-spot": 1 }
   * @param gpuCaps - Optional maximum assigned workers per machine profile
   * @param queuePool - Optional Helm/NATS queue namespace backing this logical pool. Defaults to "default".
   * @param options - Optional bundle filter, warm floor, and pinned models
   *                  (Python SDK `create_pool` parity)
   *
   * @example
   * ```typescript
   * // Create or update a pool with 2 L4 GPUs
   * await client.createPool("eval-bench", { l4: 2 });
   *
   * // With a bundle filter, warm floor, and pinned models
   * await client.createPool("eval-bench", { l4: 2 }, undefined, undefined, {
   *   bundle: "default",
   *   minimumWorkerCount: 1,
   *   pinnedModels: ["BAAI/bge-m3"],
   * });
   *
   * // Use the pool for requests
   * await client.encode("BAAI/bge-m3", { text: "Hello" }, { gpu: "eval-bench/l4" });
   *
   * // Clean up when done
   * await client.deletePool("eval-bench");
   * ```
   */
  async createPool(
    name: string,
    gpus?: Record<string, number>,
    gpuCaps?: Record<string, number>,
    queuePool?: string,
    options: CreatePoolOptions = {},
  ): Promise<void> {
    const poolPath = `/v1/pools/${pathSegment(name, "pool name")}`;
    const alreadyTracking = this.pools.has(name);

    if (options.minimumWorkerCount !== undefined && options.minimumWorkerCount < 0) {
      throw new RangeError("minimumWorkerCount must be >= 0");
    }

    // Build pool creation request
    const requestBody: {
      name: string;
      gpus?: Record<string, number>;
      gpu_caps?: Record<string, number>;
      queue_pool?: string;
      bundle?: string;
      minimum_worker_count?: number;
      pinned_models?: string[];
    } = {
      name,
    };
    if (gpus !== undefined) {
      requestBody.gpus = gpus;
    }
    if (gpuCaps) {
      requestBody.gpu_caps = gpuCaps;
    }
    if (queuePool) {
      requestBody.queue_pool = queuePool;
    }
    if (options.bundle) {
      requestBody.bundle = options.bundle;
    }
    if (options.minimumWorkerCount !== undefined) {
      requestBody.minimum_worker_count = options.minimumWorkerCount;
    }
    if (options.pinnedModels !== undefined) {
      requestBody.pinned_models = options.pinnedModels;
    }

    let response: Response;
    try {
      response = await this.poolRequest("/v1/pools", "POST", requestBody);
    } catch (error) {
      if (error instanceof SIEConnectionError) throw error;
      throw new PoolError(
        `Failed to create pool '${safeLabel(name)}' (${error instanceof Error ? error.name : "Unknown error"})`,
        name,
      );
    }
    if (response.status >= HTTP_CLIENT_ERROR_MIN) throw await poolError("create", name, response);

    if (alreadyTracking || this.pools.has(name)) {
      return;
    }

    // Start lease renewal loop for this pool (recursive setTimeout
    // prevents overlapping runs unlike setInterval)
    const abortController = new AbortController();
    const poolState = {
      timeoutId: null as ReturnType<typeof setTimeout> | null,
      abortController,
      isRenewing: false,
    };

    const renewLoop = async () => {
      if (abortController.signal.aborted) return;
      if (poolState.isRenewing) return;
      poolState.isRenewing = true;

      try {
        const renewUrl = `${this.baseUrl}${poolPath}/renew`;
        const renewHeaders: Record<string, string> = {
          Accept: JSON_CONTENT_TYPE,
        };

        if (this.apiKey) {
          renewHeaders.Authorization = `Bearer ${this.apiKey}`;
        }

        for (let attempt = 0; attempt < _LEASE_RENEWAL_MAX_RETRIES; attempt++) {
          if (abortController.signal.aborted) return;

          // Per-attempt controller: times out individual fetches and
          // forwards the pool-level abort so close()/deletePool() cancels
          // in-flight requests immediately.
          const perAttempt = new AbortController();
          const onPoolAbort = () => perAttempt.abort();
          abortController.signal.addEventListener("abort", onPoolAbort, { once: true });
          const attemptTimeout = setTimeout(() => perAttempt.abort(), this.timeout);

          try {
            const resp = await fetch(renewUrl, {
              method: "POST",
              headers: renewHeaders,
              signal: perAttempt.signal,
              redirect: "error",
            });
            if (resp.ok || mustNotBeRetried(resp)) break;
          } catch {
            // Pool-level abort → stop entirely
            if (abortController.signal.aborted) return;
            // Per-attempt timeout or network error → fall through to retry
          } finally {
            clearTimeout(attemptTimeout);
            abortController.signal.removeEventListener("abort", onPoolAbort);
          }
          if (attempt < _LEASE_RENEWAL_MAX_RETRIES - 1) {
            const aborted = await abortableSleep(
              Math.min(2 ** attempt * 1000, 10000),
              abortController.signal,
            );
            if (aborted) return;
          }
        }
      } finally {
        poolState.isRenewing = false;
      }

      // Schedule next renewal only after current run finishes
      if (!abortController.signal.aborted) {
        poolState.timeoutId = backgroundTimeout(renewLoop, DEFAULT_LEASE_RENEWAL_INTERVAL);
      }
    };

    poolState.timeoutId = backgroundTimeout(renewLoop, DEFAULT_LEASE_RENEWAL_INTERVAL);
    this.pools.set(name, poolState);
  }

  /**
   * Get information about a pool.
   *
   * @param name - Pool name to query
   * @returns PoolInfo if pool exists, null if there is no such pool
   * @throws {PoolError} If the server refuses the request for another reason.
   * @throws {SIEConnectionError} If the server cannot be reached.
   *
   * @example
   * ```typescript
   * await client.createPool("eval-bench", { l4: 2 });
   * const pool = await client.getPool("eval-bench");
   * console.log(`Pool state: ${pool?.status.state}`);
   * console.log(`Workers: ${pool?.status.assignedWorkers.length}`);
   * ```
   */
  async getPool(name: string): Promise<PoolInfo | null> {
    const response = await this.poolRequest(`/v1/pools/${pathSegment(name, "pool name")}`, "GET");
    if (response.status === 404) return null;
    if (response.status >= HTTP_CLIENT_ERROR_MIN) throw await poolError("get", name, response);

    const data = await parseTerminalJsonObject(response, "pool");
    if (!isWireObject(data.status)) {
      throw malformedReply("pool", "status is not an object", response);
    }
    const { spec, status } = data as unknown as {
      spec: PoolSpec;
      status: {
        state: string;
        assigned_workers: Array<{ name: string; url: string; gpu: string }>;
        created_at?: number;
        last_renewed?: number;
      };
    };

    return {
      name: data.name as string,
      spec,
      status: {
        state: status.state,
        assignedWorkers: status.assigned_workers,
        createdAt: status.created_at,
        lastRenewed: status.last_renewed,
      },
    };
  }

  /**
   * Delete a pool.
   *
   * @param name - Pool name to delete
   * @returns true if pool was deleted, false if pool didn't exist
   * @throws {PoolError} If the server refuses the request for another reason.
   * @throws {SIEConnectionError} If the server cannot be reached.
   *
   * @example
   * ```typescript
   * // Clean up pool when done
   * const deleted = await client.deletePool("eval-bench");
   * if (deleted) {
   *   console.log("Pool deleted successfully");
   * }
   * ```
   */
  async deletePool(name: string): Promise<boolean> {
    const poolPath = `/v1/pools/${pathSegment(name, "pool name")}`;

    // Stop lease renewal first if we're tracking this pool
    const poolState = this.pools.get(name);
    if (poolState) {
      if (poolState.timeoutId !== null) {
        clearTimeout(poolState.timeoutId);
      }
      poolState.abortController.abort();
      this.pools.delete(name);
    }

    const response = await this.poolRequest(poolPath, "DELETE");
    if (response.status === 404) return false;
    if (response.status >= HTTP_CLIENT_ERROR_MIN) throw await poolError("delete", name, response);
    return true;
  }

  private poolRequest(
    path: string,
    method: "GET" | "POST" | "DELETE",
    body?: unknown,
  ): Promise<Response> {
    const headers: Record<string, string> = {
      Accept: JSON_CONTENT_TYPE,
      [SDK_VERSION_HEADER]: SDK_VERSION,
    };
    if (body !== undefined) headers["Content-Type"] = JSON_CONTENT_TYPE;
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    return exchange(
      `${this.baseUrl}${path}`,
      {
        method,
        headers,
        body: body === undefined ? undefined : jsonText(body),
        redirect: "error",
      },
      this.timeout,
    );
  }

  private checkServerVersion(response: Response): void {
    if (this.versionWarningLogged) return;
    const serverVersion = response.headers.get(SERVER_VERSION_HEADER);
    if (!serverVersion) return;
    try {
      const sdkParts = SDK_VERSION.split(".").map(Number);
      const serverParts = serverVersion.split(".").map(Number);
      if (sdkParts.length < 2 || serverParts.length < 2) return;
      const sdkMajor = sdkParts[0];
      const sdkMinor = sdkParts[1];
      const serverMajor = serverParts[0];
      const serverMinor = serverParts[1];
      if (
        sdkMajor === undefined ||
        sdkMinor === undefined ||
        serverMajor === undefined ||
        serverMinor === undefined
      ) {
        return;
      }
      if (sdkMajor !== serverMajor || Math.abs(sdkMinor - serverMinor) > 1) {
        console.warn(
          `[SIE SDK] Version skew detected: SDK ${SDK_VERSION}, server ${safeLabel(serverVersion)}. Consider upgrading.`,
        );
        this.versionWarningLogged = true;
      }
    } catch {
      // Ignore parse errors
    }
  }

  /**
   * Parse GPU parameter into pool and GPU components.
   *
   * Supports "pool/gpu" format for pool routing.
   */
  private parseGpuParam(gpu?: string): { pool?: string; gpu?: string } {
    const effectiveGpu = gpu ?? this.gpu;

    if (!effectiveGpu) {
      return {};
    }
    checkHeaderValue(effectiveGpu, "gpu");

    // Parse "pool/gpu" format
    const parts = effectiveGpu.split("/");
    if (parts.length === 2 && parts[0] && parts[1]) {
      return { pool: parts[0], gpu: parts[1] };
    }

    return { gpu: effectiveGpu };
  }

  /**
   * Get current cluster capacity information.
   *
   * Queries the gateway's /health endpoint for cluster state. Useful for
   * checking if specific GPU types are available before sending requests.
   *
   * @param gpu - Optional filter to check specific GPU type availability
   * @returns CapacityInfo with worker count, GPU types, and worker details
   *
   * @example
   * ```typescript
   * // Check cluster state
   * const capacity = await client.getCapacity();
   * console.log(`Workers: ${capacity.workerCount}, GPUs: ${capacity.liveGpuTypes}`);
   *
   * // Check if L4 GPUs are available
   * const l4Capacity = await client.getCapacity("l4");
   * if (l4Capacity.workerCount > 0) {
   *   console.log("L4 workers available");
   * }
   * ```
   */
  async getCapacity(gpu?: string): Promise<CapacityInfo> {
    const response = await this.requestJson("/health");
    const data = await parseTerminalJsonObject(response, "health");

    // Check if this is a gateway (has 'type': 'gateway') or worker
    if (data.type !== "gateway") {
      throw new RequestError(
        "getCapacity() requires a gateway endpoint. This appears to be a worker.",
        "not_gateway",
        400,
      );
    }

    return parseCapacityInfo(data, gpu);
  }

  /**
   * Wait for GPU capacity to become available.
   *
   * Polls the gateway until workers with the specified GPU type are online.
   * This is useful for pre-warming the cluster before running benchmarks.
   *
   * @param gpu - GPU type to wait for (e.g., "l4", "a100-80gb")
   * @param options - Wait options
   * @returns CapacityInfo once capacity is available
   *
   * @example
   * ```typescript
   * // Wait for L4 capacity before running benchmarks
   * const capacity = await client.waitForCapacity("l4", { timeout: 300000 });
   * console.log(`Ready with ${capacity.workerCount} L4 workers`);
   *
   * // Wait and pre-load a model
   * const capacityWithModel = await client.waitForCapacity("l4", { model: "BAAI/bge-m3" });
   * ```
   */
  async waitForCapacity(
    gpu: string,
    options: { model?: string; timeout?: number; pollInterval?: number } = {},
  ): Promise<CapacityInfo> {
    const timeout = options.timeout ?? this.provisionTimeout;
    const pollInterval = options.pollInterval ?? 5000;
    const startTime = Date.now();

    // If model is specified, use encode with waitForCapacity to trigger
    // both scale-up and model loading
    if (options.model) {
      const target = this.parseGpuParam(gpu);
      await this.requestWithRetry(
        `/v1/encode/${modelSegment(options.model)}`,
        { items: [{ text: "warmup" }] },
        target.pool,
        target.gpu,
        true,
        options.model,
        MSGPACK_CONTENT_TYPE,
        timeout,
      );
      // After successful encode, get capacity info
      return this.getCapacity(gpu);
    }

    // Otherwise, poll capacity until workers are available
    while (true) {
      try {
        const capacity = await this.getCapacity(gpu);
        if (capacity.workerCount > 0) {
          return capacity;
        }
      } catch (error) {
        // A refusal such as a wrong key does not go away; anything else may.
        if (
          error instanceof RequestError &&
          error.statusCode !== undefined &&
          error.statusCode >= HTTP_CLIENT_ERROR_MIN &&
          error.statusCode !== HTTP_TOO_MANY_REQUESTS
        ) {
          throw error;
        }
      }

      const elapsed = Date.now() - startTime;
      if (elapsed >= timeout) {
        throw new ProvisioningError(
          `Timeout after ${elapsed}ms waiting for GPU '${gpu}' capacity`,
          gpu,
        );
      }

      // Wait before next poll
      const remaining = timeout - elapsed;
      const delay = Math.min(pollInterval, remaining);
      await sleep(delay);
    }
  }

  /**
   * Make an idempotent POST with retry logic, in msgpack unless `contentType` is JSON.
   *
   * Retried (capped by `provisionTimeout`):
   *  - 503 `PROVISIONING` / `MODEL_LOADING` when `waitForCapacity: true`
   *  - 503 `LORA_LOADING`
   *  - 503 `RESOURCE_EXHAUSTED` when `waitForCapacity: true` (bounded
   *    exponential backoff, at most `RESOURCE_EXHAUSTED_MAX_RETRIES`)
   *  - 504 gateway timeout when `waitForCapacity: true` — encode/score/
   *    extract are idempotent queue paths, so a post-publish retry is safe
   *    (unlike generate/chat, where a 504 is terminal)
   *  - `SIEConnectionError` with `kind === "connect"` when
   *    `waitForCapacity: true` (issue #95), a cut response body included
   *
   * `kind === "timeout"` is NOT retried — would extend the user-visible
   * timeout from `timeout` to `provisionTimeout`. An error with
   * `X-Should-Retry: false` is not retried either.
   */
  private async requestWithRetry(
    path: string,
    body: unknown,
    pool: string | undefined,
    gpu: string | undefined,
    waitForCapacity: boolean,
    model: string,
    contentType = MSGPACK_CONTENT_TYPE,
    provisionTimeout = this.provisionTimeout,
  ): Promise<Response> {
    const startTime = Date.now();
    const gpuNote = gpu === undefined ? "" : ` for GPU '${gpu}'`;

    // LoRA loading is bounded by a retry count and by provisionTimeout.
    // Model loading uses cumulative time check, not retry counter
    let loraRetries = 0;
    // Retry counter for server-side OOM (RESOURCE_EXHAUSTED). Bounded so a
    // stuck-at-OOM server cannot cause unbounded blocking.
    let oomRetries = 0;
    // First connect-retry is surfaced via `console.warn` (the SDK's existing
    // logging seam, cf. the version-skew warning) so a user does not silently
    // wait out the whole provision budget against an unreachable server.
    let warnedConnectRetry = false;
    // The attempt sent after a capacity wait may start when the budget ends,
    // so its in-flight result is fetched past the budget.
    let afterCapacityWait = false;
    const waitCapacity = async (delayMs: number): Promise<void> => {
      afterCapacityWait = true;
      await sleep(delayMs);
    };

    while (true) {
      const patient = afterCapacityWait;
      afterCapacityWait = false;
      let response: Response;
      try {
        response = await this.request(path, body, pool, gpu, {
          contentType,
          budgetEnd: startTime + provisionTimeout,
          patient,
        });
      } catch (err) {
        // Only retry connect-time failures; see docstring for rationale.
        if (waitForCapacity && err instanceof SIEConnectionError && err.kind === "connect") {
          const elapsed = Date.now() - startTime;
          if (elapsed < provisionTimeout) {
            if (!warnedConnectRetry) {
              warnedConnectRetry = true;
              this.warnConnectRetry(err, provisionTimeout);
            }
            const remaining = provisionTimeout - elapsed;
            const delay = Math.min(DEFAULT_RETRY_DELAY, remaining);
            await sleep(delay);
            continue;
          }
        }
        throw err;
      }

      // Short-circuit terminal load failures. The server
      // emits 502 MODEL_LOAD_FAILED for permanent classes (gated repos,
      // missing dependencies, unrecognised architectures); we must
      // surface the error immediately rather than burn the
      // MODEL_LOADING retry budget on a known-bad config.
      await throwIfModelLoadFailed(response, model);

      // Short-circuit token-budget overruns (#849).
      await throwIfInputTooLong(response, model);

      if (response.status >= HTTP_CLIENT_ERROR_MIN && mustNotBeRetried(response)) {
        if (
          response.status === 503 &&
          (await getErrorCode(response.clone())) === LORA_LOADING_ERROR_CODE
        ) {
          throw new LoraLoadingError(
            `A LoRA for '${model}' was still loading; the server says not to retry`,
            undefined, // We don't have lora name at this level
            model,
            await getErrorParam(response.clone()),
            parseRequestMetadata(response.headers),
          );
        }
        await throwFinalRefusal(response, { model, gpu }, oomRetries);
        await handleError(response, gpu);
      }

      // Handle explicit retryable 503 signals.
      if (response.status === 503) {
        const clonedResponse = response.clone();
        const errorCode = await getErrorCode(clonedResponse);

        if (errorCode === PROVISIONING_ERROR_CODE) {
          const retryAfter = getRetryAfter(response);

          if (!waitForCapacity) {
            throw new ProvisioningError(
              `No capacity available${gpuNote}. Server is provisioning.`,
              gpu,
              retryAfter,
              await getErrorParam(response.clone()),
              parseRequestMetadata(response.headers),
            );
          }

          const elapsed = Date.now() - startTime;
          if (elapsed >= provisionTimeout) {
            throw new ProvisioningError(
              `Provisioning timeout after ${elapsed}ms${gpuNote}`,
              gpu,
              retryAfter,
              await getErrorParam(response.clone()),
              parseRequestMetadata(response.headers),
            );
          }

          const delay = retryAfterOrDefault(retryAfter, applyRetryJitter(DEFAULT_RETRY_DELAY));
          const remaining = provisionTimeout - elapsed;
          const actualDelay = Math.min(delay, remaining);
          await waitCapacity(actualDelay);
          continue;
        }

        if (errorCode === LORA_LOADING_ERROR_CODE) {
          const elapsed = Date.now() - startTime;
          if (elapsed >= provisionTimeout) {
            throw new ProvisioningError(
              `Provision timeout (${provisionTimeout}ms) exceeded while a LoRA for '${model}' was loading`,
              gpu,
              getRetryAfter(response),
              await getErrorParam(response.clone()),
              parseRequestMetadata(response.headers),
            );
          }

          loraRetries += 1;

          if (loraRetries > LORA_LOADING_MAX_RETRIES) {
            throw new LoraLoadingError(
              `LoRA loading timeout after ${loraRetries} retries`,
              undefined, // We don't have lora name at this level
              model,
              await getErrorParam(response.clone()),
              parseRequestMetadata(response.headers),
            );
          }

          // Wait and retry
          const retryAfter = getRetryAfter(response);
          const delay = retryAfterOrDefault(retryAfter, LORA_LOADING_DEFAULT_DELAY);
          await waitCapacity(Math.min(delay, provisionTimeout - elapsed));
          continue;
        }

        if (errorCode === MODEL_LOADING_ERROR_CODE) {
          await waitCapacity(
            await modelLoadingRetryDelay(response, {
              waitForCapacity,
              elapsedMs: Date.now() - startTime,
              provisionTimeoutMs: provisionTimeout,
              model,
            }),
          );
          continue;
        }

        if (errorCode === RESOURCE_EXHAUSTED_ERROR_CODE) {
          const delay = nextOomRetryDelay({
            waitForCapacity,
            retryAfter: getRetryAfter(response),
            oomRetries,
            maxOomRetries: RESOURCE_EXHAUSTED_MAX_RETRIES,
            elapsedMs: Date.now() - startTime,
            provisionTimeoutMs: provisionTimeout,
            model,
            param: await getErrorParam(response.clone()),
            request: parseRequestMetadata(response.headers),
          });
          oomRetries += 1;
          await waitCapacity(delay);
          continue;
        }
      }

      // Retryable pre-execution admission backpressure (pass-2 audit B1/B2/B7):
      // a 429 RATE_LIMIT, or a retryable 503 (BILLING_CAPACITY_UNAVAILABLE /
      // QUEUE_FULL) the ladder above did not match. No work was published, so
      // retry within the provision-timeout budget honoring Retry-After; a
      // give-up throws a typed RateLimitError (429) or the server's terminal
      // 503. 402/403 credit/account errors are terminal and NOT handled here.
      const admissionDelay = await admissionRetryDelay(response, {
        startTime,
        provisionTimeoutMs: provisionTimeout,
      });
      if (admissionDelay !== undefined) {
        await waitCapacity(admissionDelay);
        continue;
      }

      // Handle 504 (gateway timeout): queued work was published, but the
      // gateway did not receive a worker result before its deadline.
      // Encode/score/extract are idempotent, so callers that opted into
      // waitForCapacity can retry within the provision budget (Python SDK
      // parity). On budget exhaustion this falls through to handleError.
      if (response.status === HTTP_GATEWAY_TIMEOUT && waitForCapacity) {
        const elapsed = Date.now() - startTime;
        if (elapsed < provisionTimeout) {
          const delay = retryAfterOrDefault(getRetryAfter(response), MODEL_LOADING_DEFAULT_DELAY);
          await waitCapacity(Math.min(delay, provisionTimeout - elapsed));
          continue;
        }
      }

      // Handle other errors
      if (!response.ok) {
        await handleError(response, gpu);
      }

      // Success
      this.checkServerVersion(response);
      return response;
    }
  }

  /**
   * Make a single POST to the SIE server (no retry logic).
   */
  private async request(
    path: string,
    body: unknown,
    pool: string | undefined,
    gpu: string | undefined,
    options: { contentType: string; budgetEnd: number; patient: boolean },
  ): Promise<Response> {
    const { contentType, budgetEnd, patient } = options;
    const url = `${this.baseUrl}${path}`;

    const headers: Record<string, string> = {
      Accept: contentType,
      [SDK_VERSION_HEADER]: SDK_VERSION,
    };

    if (body !== undefined) {
      headers["Content-Type"] = contentType;
    }

    // Pool header takes precedence for routing
    if (pool) {
      headers["X-SIE-Pool"] = pool;
    }

    if (gpu) {
      headers["X-SIE-MACHINE-PROFILE"] = gpu;
    }

    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }

    if (this.remote) {
      headers[REMOTE_HEADER] = this.remote;
    }

    let payload: RequestInit["body"];
    if (body !== undefined) {
      payload = contentType === JSON_CONTENT_TYPE ? jsonText(body) : packMessage(body);
    }
    const { response } = await this.postAndFollow(url, payload, headers, {
      timeoutMs: this.timeout,
      budgetEnd,
      patient,
      gpu,
    });
    return response;
  }

  /**
   * Make a JSON HTTP request to the SIE server.
   * Used for endpoints that return JSON (e.g., /v1/models, /health).
   */
  private async requestJson(path: string, method: "GET" | "POST" = "GET"): Promise<Response> {
    const url = `${this.baseUrl}${path}`;

    const headers: Record<string, string> = {
      Accept: "application/json",
      [SDK_VERSION_HEADER]: SDK_VERSION,
    };

    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }

    const response = await exchange(url, { method, headers, redirect: "error" }, this.timeout);

    if (!response.ok) {
      await handleError(response);
    }

    return response;
  }

  // ---------------------------------------------------------------------------
  // Jobs namespace, on the keyed gateway (`/v1/jobs`).
  // ---------------------------------------------------------------------------

  /**
   * One JSON request whose reply is an object, a list, or an empty body, which
   * reads as `{}`.
   */
  private async jsonRequest<T>(
    path: string,
    method: "GET" | "POST" | "DELETE",
    body?: unknown,
    timeoutMs?: number,
    onError?: (response: Response) => Promise<void>,
  ): Promise<T> {
    const response = await this.exchangeJson(path, method, body, timeoutMs, onError);
    const reply = new Uint8Array(await response.arrayBuffer());
    if (reply.byteLength === 0) return {} as T;
    const data = decodeJson(reply, response, "gateway");
    if (data === null || typeof data !== "object") {
      throw terminalResponseError("Unexpected gateway response shape", response, reply.byteLength);
    }
    return data as T;
  }

  /**
   * One JSON request over `fetch` to a path under the base URL, with the
   * client's bearer key.
   *
   * `onError` runs BEFORE the generic {@link handleError} dispatch, so a route
   * with its own typed failure taxonomy (the #2435 cost estimate's unroutable
   * verdict) can short-circuit without a second copy of this request path.
   *
   * A string `body` is sent as it is: it is JSON already.
   */
  private async exchangeJson(
    path: string,
    method: "GET" | "POST" | "DELETE",
    body?: unknown,
    timeoutMs: number = this.timeout,
    onError?: (response: Response) => Promise<void>,
  ): Promise<Response> {
    const url = `${this.baseUrl}${path}`;
    const headers: Record<string, string> = {
      Accept: JSON_CONTENT_TYPE,
      [SDK_VERSION_HEADER]: SDK_VERSION,
    };
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    const init: Omit<RequestInit, "signal"> = { method, headers, redirect: "error" };
    if (body !== undefined) {
      headers["Content-Type"] = JSON_CONTENT_TYPE;
      init.body = typeof body === "string" ? body : jsonText(body);
    }

    const response = await exchange(url, init, checkedTimeout(timeoutMs));
    if (!response.ok) {
      if (onError) await onError(response);
      await handleError(response);
    }
    this.checkServerVersion(response);
    return response;
  }

  /**
   * `POST` new work, sending it again while the gateway refuses it as busy.
   *
   * {@link submitRetryDelay} decides what is retried. Each attempt has the whole
   * submit timeout, because a shorter one could give up on a submit the server
   * accepts. No retry starts later than one submit timeout after the first
   * attempt, or `provisionTimeout` when that is shorter.
   */
  private async submitJson<T>(path: string, body: unknown): Promise<T> {
    // Serialized once, so a caller that changes its items during a wait does
    // not change the job.
    const json = jsonText(body);
    const timeoutMs = Math.max(this.timeout, DEFAULT_LONG_RUNNING_TIMEOUT);
    const provisionTimeoutMs = Math.min(timeoutMs, this.provisionTimeout);
    const startTime = Date.now();
    while (true) {
      const retry: { delayMs?: number } = {};
      try {
        return await this.jsonRequest<T>(path, "POST", json, timeoutMs, async (response) => {
          retry.delayMs = await submitRetryDelay(response, { startTime, provisionTimeoutMs });
        });
      } catch (error) {
        if (retry.delayMs === undefined) throw error;
        await sleep(retry.delayMs);
        // A wait can end late, for example when the computer slept.
        if (Date.now() - startTime > provisionTimeoutMs) throw error;
      }
    }
  }

  private async jobSubmit(options: SubmitJobOptions): Promise<JobSubmitResult> {
    return this.submitJson<JobSubmitResult>("/v1/jobs", buildJobBody(options));
  }

  private async jobGet(
    jobId: string,
    timeoutMs?: number,
    onError?: (response: Response) => Promise<void>,
  ): Promise<JobStatus> {
    return this.jsonRequest<JobStatus>(
      `/v1/jobs/${pathSegment(jobId, "job id")}`,
      "GET",
      undefined,
      timeoutMs,
      onError,
    );
  }

  private async jobList(): Promise<JobStatus[]> {
    const data = await this.jsonRequest<{ object?: string; data?: JobStatus[] }>("/v1/jobs", "GET");
    return Array.isArray(data) ? data : (data.data ?? []);
  }

  private async jobCancel(jobId: string): Promise<JobStatus> {
    return this.jsonRequest<JobStatus>(`/v1/jobs/${pathSegment(jobId, "job id")}/cancel`, "POST");
  }

  private async jobResults(jobId: string): Promise<JobResults> {
    let refreshes = 0;
    for (;;) {
      const job = await this.jobGet(jobId);
      const state = job.state;
      if (!state || !TERMINAL_JOB_STATES.has(state)) {
        throw new RequestError(
          `job ${jobId} is ${JSON.stringify(state)}, not terminal; results are decodable only after the job reaches a terminal state (succeeded/failed/suspended/cancelled)`,
          JOB_NOT_TERMINAL_ERROR_CODE,
          409,
        );
      }
      const chunks = jobChunks(job);
      const items: JobResultItem[] = [];
      try {
        for (const chunk of chunks) {
          // A `failed` chunk still carries a ref with its SUCCESSFUL siblings
          // (which are billed) plus the per-item failures, so its ref is read
          // too — only chunks with no ref at all are skipped. Each item's
          // `success`/`error` distinguishes the two.
          if (!chunk.ref) continue;
          const raw = await this.readRef(chunk.ref);
          try {
            items.push(...decodeChunkBytes(raw));
          } catch (error) {
            // Garbage bytes are a DECODE fault, not proof of failed
            // publication/billing — confine it and flag it distinctly rather
            // than folding it into the neutral incompleteness warning below.
            if (!(error instanceof MalformedChunkError)) throw error;
            console.warn(
              `[SIE SDK] job ${safeLabel(jobId)} chunk (seq=${Number.isSafeInteger(chunk.seq) ? chunk.seq : "?"}) ref could not be decoded (malformed bytes); its items are omitted from the results`,
            );
          }
        }
      } catch (error) {
        const refreshable =
          error instanceof RequestError &&
          error.statusCode === 404 &&
          error.code === JOB_RESULT_NOT_FOUND_ERROR_CODE;
        if (refreshable && refreshes < JOB_RESULT_REF_MAX_REFRESHES) {
          refreshes += 1;
          continue;
        }
        throw error;
      }
      const withDims = items.find((it) => it.dims != null);
      const retrieved = items.length;
      const totalItems = job.total_items;
      // Only a validated count is compared and shown: the status document is
      // not validated, and a string such as "\n2" would pass the comparison.
      if (Number.isSafeInteger(totalItems) && retrieved < (totalItems as number)) {
        // Neutral: state only what is known (fewer items decoded than the job's
        // item count). Do NOT assert a cause — the shortfall may be an
        // unpublished chunk OR an undecodable ref, and this call cannot prove
        // billing from the status doc.
        console.warn(
          `[SIE SDK] job ${safeLabel(jobId)} results are incomplete: retrieved ${retrieved} of ${totalItems} items`,
        );
      }
      return {
        job_id: job.id ?? jobId,
        state,
        total_items: totalItems,
        settled_credits: job.settled_credits,
        settled_credits_decimal: parseCreditsDecimal(job.settled_credits_decimal),
        chunks,
        retrieved,
        dims: withDims ? withDims.dims : null,
        items,
      };
    }
  }

  private async jobWait(
    jobId: string,
    options?: { timeoutMs?: number; pollMs?: number; raiseOnFailure?: boolean },
  ): Promise<JobStatus> {
    const timeoutMs = options?.timeoutMs ?? DEFAULT_JOB_WAIT_TIMEOUT;
    const pollMs = options?.pollMs ?? DEFAULT_JOB_WAIT_POLL;
    const deadline = Date.now() + timeoutMs;
    // Set while a failed poll is tried again: that poll must end with the wait.
    let retryTimeoutMs: number | undefined;
    for (;;) {
      let retryForbidden = false;
      let job: JobStatus;
      try {
        job = await this.jobGet(jobId, retryTimeoutMs, async (response) => {
          retryForbidden = mustNotBeRetried(response);
        });
      } catch (error) {
        if (retryForbidden) throw error;
        if (
          retryTimeoutMs !== undefined &&
          error instanceof SIEConnectionError &&
          error.kind === "timeout" &&
          Date.now() >= deadline
        ) {
          throw new RequestError(
            `job ${jobId} did not finish within ${timeoutMs}ms`,
            "job_wait_timeout",
            504,
          );
        }
        const delay = jobPollRetryDelay(error, pollMs, deadline - Date.now());
        if (delay === undefined) throw error;
        await sleep(delay);
        const remainingMs = deadline - Date.now();
        if (remainingMs <= 0) throw error;
        retryTimeoutMs = Math.min(this.timeout, remainingMs);
        continue;
      }
      retryTimeoutMs = undefined;
      const state = job.state;
      if (state && TERMINAL_JOB_STATES.has(state)) {
        if (options?.raiseOnFailure && state !== "succeeded") {
          const outcome = job.outcome;
          const errorCode = job.error_code;
          const reason =
            outcome || errorCode
              ? ` (outcome=${JSON.stringify(outcome)}, error_code=${JSON.stringify(errorCode)})`
              : "";
          throw new JobFailedError(`job ${jobId} terminated ${JSON.stringify(state)}${reason}`, {
            jobId: job.id ?? jobId,
            state,
            outcome,
            errorCode,
          });
        }
        return job;
      }
      if (Date.now() >= deadline) {
        throw new RequestError(
          `job ${jobId} still ${JSON.stringify(job.state)} after ${timeoutMs}ms`,
          "job_wait_timeout",
          504,
        );
      }
      await sleep(pollMs);
    }
  }

  /** Retrieve a chunk's payload-store ref (http(s) URL). */
  private async readRef(ref: string): Promise<Uint8Array> {
    if (!ref.startsWith("http://") && !ref.startsWith("https://")) {
      throw new RequestError(
        "cannot retrieve a payload-store ref that is not an http(s) URL",
        "bad_ref",
        400,
      );
    }
    const response = await exchange(
      ref,
      { headers: { Accept: "application/octet-stream" }, redirect: "error" },
      this.timeout,
    );
    if (!response.ok) {
      await handleError(response);
    }
    return new Uint8Array(await response.arrayBuffer());
  }

  // ---------------------------------------------------------------------------
  // Files + batches namespaces — the OpenAI-compatible file /
  // batch surface on the keyed gateway. Method names/args mirror `openai.files`
  // / `openai.batches` so switching an OpenAI-batch caller to the SDK is
  // mechanical.
  // ---------------------------------------------------------------------------

  /** POST a raw body and parse the JSON response (bearer auth reused). */
  private async rawPostJson<T>(
    path: string,
    body: FileUploadInput,
    contentType: string,
    timeoutMs: number,
    owner: string,
  ): Promise<T> {
    const url = `${this.baseUrl}${path}`;
    const headers: Record<string, string> = {
      Accept: JSON_CONTENT_TYPE,
      "Content-Type": contentType,
      [SDK_VERSION_HEADER]: SDK_VERSION,
    };
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;

    const response = await exchange(
      url,
      { method: "POST", headers, body, redirect: "error" },
      timeoutMs,
    );
    if (!response.ok) {
      await handleError(response);
    }
    this.checkServerVersion(response);
    return (await parseTerminalJsonObject(response, owner)) as T;
  }

  /** GET raw bytes (bearer auth reused); used to download a file's content. */
  private async rawGetBytes(path: string): Promise<Uint8Array> {
    const url = `${this.baseUrl}${path}`;
    const headers: Record<string, string> = {
      Accept: "application/jsonl",
      [SDK_VERSION_HEADER]: SDK_VERSION,
    };
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;

    const response = await exchange(
      url,
      { method: "GET", headers, redirect: "error" },
      this.timeout,
    );
    if (!response.ok) {
      await handleError(response);
    }
    this.checkServerVersion(response);
    return new Uint8Array(await response.arrayBuffer());
  }

  private async fileUpload(
    file: FileUploadInput,
    options?: { purpose?: string; filename?: string },
  ): Promise<SIEFile> {
    const purpose = options?.purpose ?? "batch";
    const filename = resolveUploadFilename(file, options?.filename);
    const query = new URLSearchParams({ purpose, filename }).toString();
    const body: FileUploadInput = file instanceof ArrayBuffer ? new Uint8Array(file) : file;
    return this.rawPostJson<SIEFile>(
      `/v1/files?${query}`,
      body,
      "application/jsonl",
      Math.max(this.timeout, DEFAULT_LONG_RUNNING_TIMEOUT),
      "file",
    );
  }

  private async fileRetrieve(fileId: string): Promise<SIEFile> {
    return this.jsonRequest<SIEFile>(`/v1/files/${pathSegment(fileId, "file id")}`, "GET");
  }

  private async fileList(options?: {
    after?: string;
    limit?: number;
    order?: "asc" | "desc";
    purpose?: string;
  }): Promise<SIEFile[]> {
    return (await this.fileListPage(options)).data ?? [];
  }

  private async fileListPage(options?: {
    after?: string;
    limit?: number;
    order?: "asc" | "desc";
    purpose?: string;
  }): Promise<FileList> {
    const query = new URLSearchParams();
    if (options?.after !== undefined) query.set("after", options.after);
    if (options?.limit !== undefined) query.set("limit", String(options.limit));
    if (options?.order !== undefined) query.set("order", options.order);
    if (options?.purpose !== undefined) query.set("purpose", options.purpose);
    const suffix = query.size > 0 ? `?${query.toString()}` : "";
    const data = await this.jsonRequest<FileList | SIEFile[]>(`/v1/files${suffix}`, "GET");
    if (!Array.isArray(data)) return data;
    return {
      object: "list",
      data,
      first_id: data[0]?.id ?? null,
      last_id: data.at(-1)?.id ?? null,
      has_more: false,
    };
  }

  private async fileContent(fileId: string): Promise<Uint8Array> {
    return this.rawGetBytes(`/v1/files/${pathSegment(fileId, "file id")}/content`);
  }

  private async fileDelete(fileId: string): Promise<FileDeleted> {
    return this.jsonRequest<FileDeleted>(`/v1/files/${pathSegment(fileId, "file id")}`, "DELETE");
  }

  private async batchCreate(options: {
    input_file_id: string;
    endpoint?: string;
    completion_window?: string;
    metadata?: Record<string, unknown>;
  }): Promise<Batch> {
    const body: Record<string, unknown> = {
      input_file_id: options.input_file_id,
      endpoint: options.endpoint ?? "/v1/embeddings",
      completion_window: options.completion_window ?? "24h",
    };
    if (options.metadata !== undefined) {
      body.metadata = options.metadata;
    }
    return this.submitJson<Batch>("/v1/batches", body);
  }

  private async batchRetrieve(batchId: string): Promise<Batch> {
    return this.jsonRequest<Batch>(`/v1/batches/${pathSegment(batchId, "batch id")}`, "GET");
  }

  private async batchList(options?: {
    after?: string;
    limit?: number;
  }): Promise<Batch[]> {
    return (await this.batchListPage(options)).data ?? [];
  }

  private async batchListPage(options?: {
    after?: string;
    limit?: number;
  }): Promise<BatchList> {
    const query = new URLSearchParams();
    if (options?.after !== undefined) query.set("after", options.after);
    if (options?.limit !== undefined) query.set("limit", String(options.limit));
    const suffix = query.size > 0 ? `?${query.toString()}` : "";
    const data = await this.jsonRequest<BatchList | Batch[]>(`/v1/batches${suffix}`, "GET");
    if (!Array.isArray(data)) return data;
    return {
      object: "list",
      data,
      first_id: data[0]?.id ?? null,
      last_id: data.at(-1)?.id ?? null,
      has_more: false,
    };
  }

  private async batchCancel(batchId: string): Promise<Batch> {
    return this.jsonRequest<Batch>(
      `/v1/batches/${pathSegment(batchId, "batch id")}/cancel`,
      "POST",
    );
  }

  private buildWsUrl(path: string): string {
    const url = new URL(this.baseUrl);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    url.pathname = `${url.pathname.replace(/\/$/, "")}${path}`;
    url.search = "";
    return url.toString();
  }

  private createWebSocket(url: string): WebSocket {
    const headers: Record<string, string> | undefined = this.apiKey
      ? { Authorization: `Bearer ${this.apiKey}` }
      : undefined;

    try {
      if (!headers) {
        return new WebSocket(url);
      }
      // Node takes the headers in an options object as the second argument. A
      // browser takes `(url, protocols)` only and drops a third argument. Use
      // `Reflect.construct` with a runtime args array so the call site doesn't
      // statically appear to pass arguments the lib.dom WebSocket type lacks.
      const inNode = typeof process !== "undefined" && process.versions?.node !== undefined;
      const args: unknown[] = inNode ? [url, { headers }] : [url, [], { headers }];
      return Reflect.construct(WebSocket, args) as WebSocket;
    } catch (error) {
      if (headers) {
        throw new SIEConnectionError(
          "WebSocket auth headers are not supported in this environment",
        );
      }
      throw error;
    }
  }

  private async detectEndpointType(): Promise<"cluster" | "worker"> {
    const url = `${this.baseUrl}/health`;
    const headers: Record<string, string> = { Accept: "application/json" };
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }

    try {
      const response = await fetchBuffered(
        url,
        { method: "GET", headers, redirect: "error" },
        this.timeout,
      );

      if (!response.ok) {
        return "worker";
      }

      const data = (await response.json()) as { type?: string };
      return data.type === "gateway" ? "cluster" : "worker";
    } catch {
      return "worker";
    }
  }
}
