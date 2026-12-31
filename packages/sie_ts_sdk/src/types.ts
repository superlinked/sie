/**
 * Types for the SIE TypeScript SDK
 *
 * These types mirror the Python SDK (packages/sie_sdk/src/sie_sdk/types.py)
 * for full feature parity.
 */

import type { ImageInput, ImageWireFormat } from "./images.js";

/**
 * Output dtype options for quantized embeddings.
 * Matches Python DType literal.
 */
export type DType = "float32" | "float16" | "bfloat16" | "int8" | "uint8" | "binary" | "ubinary";

/**
 * The `outputDtype` values an encode request may ask for. Matches Python
 * `OutputDType`: the server refuses `bfloat16` as an output dtype.
 */
export type OutputDType = "float32" | "float16" | "int8" | "uint8" | "binary" | "ubinary";

/**
 * Output type options for encode operation.
 */
export type OutputType = "dense" | "sparse" | "multivector";

/**
 * Document input for composite-document extractors (PDF, DOCX, HTML, ...).
 *
 * The wire format is the document bytes plus an optional format hint. The
 * hint is advisory — adapters may sniff the bytes when it is missing or
 * unrecognized.
 */
export interface DocumentInput {
  /** Document bytes (raw file content) */
  data: Uint8Array;
  /** Document format hint: "pdf", "docx", "html", etc. */
  format?: string;
}

/** Encoded audio bytes and optional decoder metadata. */
export interface AudioInput {
  /** Encoded audio bytes (WAV, MP3, FLAC, etc.) */
  data: Uint8Array;
  /** Audio container/codec format hint */
  format?: string;
  /** Source sample rate in Hz, when known */
  sampleRate?: number;
}

/** Encoded video bytes and an optional container hint. */
export interface VideoInput {
  /** Encoded video bytes (MP4/MOV, WebM/Matroska, or AVI) */
  data: Uint8Array;
  /** Video container format hint: "mp4", "webm", etc. */
  format?: string;
}

/**
 * A single item to encode, score, or extract from.
 *
 * For simple text encoding, just use `{ text: "your text here" }`.
 *
 * @example
 * // Simple text
 * { text: "Hello world" }
 *
 * // With ID for tracking through results
 * { id: "doc-1", text: "Document text" }
 *
 * // With images for multimodal models (ColPali, CLIP)
 * { text: "Description", images: [imageBytes] }
 *
 * // With a document for composite-document extractors (Docling, ...)
 * { document: { data: pdfBytes, format: "pdf" } }
 *
 * // Pre-encoded multivector (for use with maxsim utility)
 * { multivector: [tokenEmbedding1, tokenEmbedding2, ...] }
 */
export interface Item {
  /** Optional ID to track this item through results */
  id?: string;
  /** Text content to encode */
  text?: string;
  /** Images for multimodal models; converted to wire format by the client */
  images?: (ImageInput | ImageWireFormat)[];
  /** Document for composite-document extractors (PDF, DOCX, HTML, ...) */
  document?: DocumentInput;
  /** Pre-encoded multivector (for use with maxsim utility) */
  multivector?: Float32Array[];
  /** Arbitrary metadata (passed through to results) */
  metadata?: Record<string, unknown>;
}

/** An item accepted by encode(), including an optional video for models that declare video input. */
export interface EncodeItem extends Item {
  /** Encoded video, optionally with a container hint. */
  video?: VideoInput | Uint8Array;
}

/** An item accepted by extract(), including optional encoded audio. */
export interface ExtractItem extends Item {
  /** Encoded audio for speech extraction, optionally with decoder metadata. */
  audio?: AudioInput | Uint8Array;
}

/**
 * Sparse vector result with non-zero indices and values.
 * Used by SPLADE-type models.
 */
export interface SparseResult {
  /** Token indices with non-zero weights */
  indices: Int32Array;
  /** Weight values for each index */
  values: Float32Array;
}

/**
 * Server-side timing breakdown for a request.
 */
export interface TimingInfo {
  totalMs?: number;
  queueMs?: number;
  tokenizationMs?: number;
  inferenceMs?: number;
}

/**
 * Authoritative units settled for one completed HTTP request.
 *
 * `creditsCharged`/`rateBookVersion` are the SETTLED charge as this response
 * BODY reported it — never an estimate, never a reservation, and never
 * fabricated. They are published whenever the gateway could write them into
 * this body, including on a billing-fault response, where dispatches that rated
 * cleanly are burned before the fault is returned, so the charge is real even
 * though the result was not delivered. An explicit `0` is a settlement that
 * cost nothing.
 *
 * Their ABSENCE means the body did not carry a settled charge — NOT that
 * nothing was charged. A body the gateway must leave byte-for-byte intact (an
 * opaque content type, one it cannot safely rewrite or buffer) still settles
 * and still charges, and reports the debit only in the `x-sie-credits-debited`
 * header. Read `RequestMetadata.creditsDebited` for the authoritative answer:
 * the SDK fills it from this block when present and from that header
 * otherwise, so it is absent only when nothing was charged.
 */
export interface RequestUsage {
  inputTokens?: number;
  pairs?: number;
  /** Caller-content tokens of a score request (query, documents, supplied instruction). */
  contentInputTokens?: number;
  images?: number;
  pages?: number;
  outputTokens?: number;
  audioMs?: number;
  creditsCharged?: number;
  rateBookVersion?: string;
  /** `creditsCharged` with up to six decimals, such as `"0.140000"`, when reported. */
  creditsChargedDecimal?: string;
}

/** Optional gateway metadata from the successful terminal response. */
/** Which side served a request: SIE's own capacity or a remote upstream. */
export const SERVED_BY_VALUES = ["local", "remote"] as const;
export type ServedBy = (typeof SERVED_BY_VALUES)[number];

/** Why a request for the bare model name was served through its remote profile. */
export const FALLBACK_REASONS = [
  "provisioning",
  "model_loading",
  "saturated",
  "unhealthy",
] as const;
export type FallbackReason = (typeof FALLBACK_REASONS)[number];

/** An upstream name, as `X-SIE-Upstream` carries it. */
export const UPSTREAM_NAME_PATTERN = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;

/** An SIE error code, as `X-SIE-Fallback-Error` carries it. */
export const FALLBACK_ERROR_PATTERN = /^[A-Za-z][A-Za-z0-9_]{0,63}$/;

export interface RequestMetadata {
  id?: string;
  /** Worker-origin immutable release/runtime identity digest. */
  executionIdentitySha256?: string;
  /** Stable release/deployment binding shared by placement variants. */
  executionBindingSha256?: string;
  /** Opaque local worker process used by numerical equivalence probes. */
  runtimeInstanceId?: string;
  usage?: RequestUsage;
  /**
   * Exact committed debit — the authoritative charge for this request.
   * Body-first (`usage.credits_charged`), falling back to the
   * `x-sie-credits-debited` header, which the gateway sets on every
   * non-streamed response whose settlement committed (including billing-fault
   * responses and bodies it left untouched). The two always agree when both
   * are present. Absence here — unlike absence inside `usage` — does mean
   * nothing was charged. Streamed responses carry no headers at all: their
   * charge rides the terminal usage chunk.
   */
  creditsDebited?: number;
  /**
   * `creditsDebited` with up to six decimals, such as `"0.140000"`, when the
   * response reported it (`usage.credits_charged_decimal` or the
   * `x-sie-credits-debited-decimal` header).
   */
  creditsDebitedDecimal?: string;
  /** Immutable rate-book version that rated `creditsDebited`, when reported. */
  rateBookVersion?: string;
  /** Which side served the request: `local` capacity, or a `remote` upstream named in `upstream`. */
  servedBy?: ServedBy;
  /** The upstream that served the request, when `servedBy` is `remote`. */
  upstream?: string;
  /** Why a request for the bare model name was served remotely instead of by local capacity. */
  fallbackReason?: FallbackReason;
  /**
   * Error code of a remote attempt that failed. The response is then the
   * local refusal that the remote attempt was meant to replace.
   */
  fallbackError?: string;
}

/**
 * Result of encoding a single item.
 *
 * Contains the item ID (if provided) and one or more output representations
 * depending on what was requested via outputTypes.
 */
export interface EncodeResult {
  /** Model identity returned by the server */
  model?: string;
  /** Item ID (echoed from request if provided) */
  id?: string;
  /** Dense embedding vector, shape [dims] */
  dense?: Float32Array;
  /** Sparse embedding with indices and values */
  sparse?: SparseResult;
  /** Multi-vector embedding for late interaction models, shape [numTokens][tokenDims] */
  multivector?: Float32Array[];
  /**
   * `true` only when the item's text was longer than the model's input window
   * and was cut to fit before encoding. Absent otherwise. A missing field does
   * not prove that the input fit: some backends never set it, such as the
   * Candle worker and embeddings served through SGLang. A cut made only because
   * of a shorter query limit, a lower per-request limit, or an added prefix,
   * template or instruction is not reported either.
   */
  truncated?: true;
  /** Server-side timing breakdown */
  timing?: TimingInfo;
  /** Request-scoped usage and settled debit, when supplied by the gateway. */
  request?: RequestMetadata;
}

/**
 * Model dimension information.
 */
export interface ModelDims {
  dense?: number;
  sparse?: number;
  multivector?: number;
}

/**
 * Advertised model capabilities.
 *
 * Mirrors the gateway `capabilities` object on each `/v1/models` entry
 * (`ModelCapabilitiesWire`). All fields are optional; their presence
 * depends on what the model config declares. `grammar` lists the
 * supported grammar kinds ("json_schema" | "regex" | "ebnf").
 * `code`/`sql`/`guard` are informational flags advertising validated
 * generation jobs that back the model="code"/"sql"/"guard" aliases.
 *
 * These flags mean the model *supports* a task — they are NOT a
 * precision-independent quality SLA. A flag is true at the model level even
 * when quality is profile/precision-dependent (e.g. `sql` quality regresses
 * under FP8; route SQL-critical traffic to a BF16 bundle via the `sql` alias).
 */
export interface ModelCapabilities {
  /** Whether the model supports incremental public generation output */
  streaming?: boolean | null;
  /** Whether the model answers chat requests; false when it only takes a prompt */
  chat?: boolean | null;
  /** Supported grammar kinds: ["json_schema", "regex", "ebnf"] */
  grammar?: string[];
  /** Whether the model supports tool / function calling */
  tools?: boolean;
  /** Union of LoRA served-names across profiles (display summary) */
  lora_adapters?: string[];
  /** Per-profile LoRA served-names, keyed by profile name */
  profile_lora_adapters?: Record<string, string[]>;
  /** Validated for code generation; backs model="code" */
  code?: boolean;
  /** Supports text-to-SQL; backs model="sql". Precision-sensitive (FP8 regresses SQL) — a support flag, not a per-profile quality guarantee. */
  sql?: boolean;
  /** Generative guard model; backs model="guard" */
  guard?: boolean;
  /** How `reasoning_effort` steers the model's reasoning; null when nothing lets it reason */
  reasoning?: ModelReasoning | null;
}

/**
 * How a model's reasoning can be steered with the chat `reasoning_effort` field.
 */
export interface ModelReasoning {
  /** Accepted `reasoning_effort` values in OpenAI's order; empty means the field is refused */
  effort?: string[];
  /** The value the model runs at when a request names none; null when it is not a declared value */
  default_effort?: string | null;
  /** The value a grammar-constrained request (a `response_format` other than `text`) runs at when it names none; null when it follows `default_effort` */
  grammar_effort?: string | null;
  /** The hard reasoning-token ceiling of each value that has one; other values only instruct the model */
  budget_tokens?: Record<string, number>;
}

/**
 * One entry of `ModelInfo.profiles`.
 *
 * Mirrors the server's `ProfileInfo` and the gateway's `ProfileInfoWire`.
 * `is_default` marks the profile served when a request names the bare model
 * id rather than `model@profile`.
 */
export interface ProfileInfo {
  /** Whether this profile is served for a bare (un-suffixed) model id */
  is_default?: boolean;
  /** Immutable local-profile digest; absent/null when it cannot be identified. */
  identity?: string | null;
  /** Operator-bound upstream/model/profile contract digest. */
  remote_contract_sha256?: string | null;
  /** Digest of the serving code that runs this remote profile. */
  remote_execution_sha256?: string | null;
  runtime_instance_id?: string | null;
}

/**
 * Diagnostic detail for a recorded model load failure.
 *
 * Present as `ModelInfo.lastError` when the registry holds a sticky failure
 * (normally alongside `state === "failed"`), `null` otherwise.
 *
 * `permanent` is the field to branch on: `true` means the load will not
 * auto-retry and an operator must intervene, so a client should surface the
 * failure rather than poll.
 */
export interface ModelLoadError {
  /** Stable enum value ("GATED", "OOM", ...) for client routing */
  code: string;
  /** Human-readable summary, including the underlying exception */
  message: string;
  /** How many load attempts have failed so far */
  attempts: number;
  /** True when the failure will not auto-retry */
  permanent: boolean;
}

/** Queue-depth breakdown for one (model, pool) pair. */
export interface PendingGenerationGroup {
  model: string;
  display_model: string;
  pool: string;
  count: number;
  waiting_first_chunk: number;
  active_streams: number;
  republished: number;
  oldest_request_age_ms: number;
}

/**
 * In-flight generation work the gateway holds for a model.
 *
 * Gateway-only: a single `sie_server` has no queue and omits the field. This
 * is a point-in-time telemetry snapshot, not model metadata — for continuous
 * monitoring prefer `watch()` over polling `/v1/models`.
 */
export interface PendingGeneration {
  total: number;
  groups: PendingGenerationGroup[];
}

/**
 * How the bare model name is served. Part of every `/v1/models` entry a
 * server that supports remote backends emits.
 */
export interface ModelRouting {
  /** `null` means local capacity only */
  policy: "remote_only" | "fallback" | "threshold" | null;
  /** Kind of the upstream a remote profile calls, `null` without one */
  upstream_kind: "sie" | "openai" | null;
}

/**
 * Information about a model returned by listModels().
 *
 * Top-level keys are camelCased from the wire (see `WireModelInfo`); nested
 * objects keep their wire shape. The declared set is pinned by
 * `packages/wire-fixtures/model_info.json` and enforced in
 * `tests/wireContract.test.ts`. The OpenAI-compat keys id/object/created/
 * owned_by that `GET /v1/models/{model}` merges in are deliberately excluded
 * — see that fixture for why.
 */
export interface ModelInfo {
  /** Model name/identifier */
  name: string;
  /** Whether the model is currently loaded in memory. Prefer `state`. */
  loaded: boolean;
  /**
   * Lifecycle state, including the terminal "failed" branch.
   *
   * `loaded` cannot distinguish "available" from "loading" from "failed" —
   * all three report false.
   */
  state?: ModelState;
  /** Recorded load failure (when `state === "failed"`), else null */
  lastError?: ModelLoadError | null;
  /** Supported input types: ["text"], ["text", "image"], ["text", "document"], etc. */
  inputs: string[];
  /** Supported output types: ["dense"], ["dense", "sparse"], etc. */
  outputs: string[];
  /** Embedding dimensions for each output type */
  dims?: ModelDims;
  /** Maximum sequence length the model supports; null when the config pins none */
  maxSequenceLength?: number | null;
  /** Prompt plus completion tokens the route admits; null without a generate task */
  contextLength?: number | null;
  /** The largest output-token request the route admits; null without a generate task */
  maxOutputTokens?: number | null;
  /** Pinned HF commit SHA for the weights; null for unpinned/package-backed models */
  revision?: string | null;
  /** One line about the model; "" when the catalog sets none */
  description?: string;
  /** Release date of the served weights, YYYY-MM-DD; "" when the catalog sets none */
  releaseDate?: string;
  /** Servable profiles keyed by name; address one as "model@profile" */
  profiles?: Record<string, ProfileInfo>;
  /** Single-server ready LoRA names; absent on gateways (not fleet residency). */
  lora_adapters?: string[];
  /** Advertised model capabilities; null for models with no `generate` task */
  capabilities?: ModelCapabilities | null;
  /** Gateway-only queue snapshot; absent when talking to a single server */
  pendingGeneration?: PendingGeneration;
  /** Routing policy and upstream kind; absent from servers that predate remote backends */
  routing?: ModelRouting;
  /**
   * Short task-tier names that resolve to this model, e.g. ["rerank-fast"].
   * Send one anywhere a model id is accepted. The gateway's internal routing
   * defaults are never listed.
   *
   * Required, and empty when the model has none: `toModelInfo` normalizes a
   * missing wire value to `[]`. A single SIE server emits no aliases at all,
   * and making callers null-check for that would throw away the whole point
   * of the gateway always sending an explicit empty list.
   */
  aliases: string[];
  /** The LoRA adapter each of `aliases` selects, by alias; absent when none of them selects one. */
  aliasLoras?: Record<string, string>;
}

/**
 * A `/v1/models` entry exactly as the gateway emits it, before the client
 * camelCases the seven renamed top-level keys.
 *
 * Declared once here (rather than inline per call site) so `listModels` and
 * `getModel` cannot drift apart, and so the emitted key set has a single
 * runtime witness for the golden-fixture test.
 */
export interface WireModelInfo {
  name: string;
  loaded: boolean;
  state?: ModelState;
  last_error?: ModelLoadError | null;
  inputs: string[];
  outputs: string[];
  dims?: ModelDims;
  max_sequence_length?: number | null;
  context_length?: number | null;
  max_output_tokens?: number | null;
  revision?: string | null;
  description?: string;
  release_date?: string;
  profiles?: Record<string, ProfileInfo>;
  lora_adapters?: string[];
  capabilities?: ModelCapabilities | null;
  pending_generation?: PendingGeneration;
  routing?: ModelRouting;
  aliases?: string[];
  alias_loras?: Record<string, string>;
}

/**
 * Exhaustive by construction: `Record<keyof WireModelInfo, true>` rejects the
 * object literal if a wire key is missing, and excess-property checking
 * rejects a key that is not on `WireModelInfo`. So this stays in lockstep with
 * the interface, and `MODEL_INFO_WIRE_FIELDS` gives the wire-contract test a
 * runtime value to compare against the golden fixture.
 */
const MODEL_INFO_WIRE_FIELD_SET: Record<keyof WireModelInfo, true> = {
  alias_loras: true,
  aliases: true,
  capabilities: true,
  context_length: true,
  description: true,
  dims: true,
  inputs: true,
  last_error: true,
  loaded: true,
  lora_adapters: true,
  max_output_tokens: true,
  max_sequence_length: true,
  name: true,
  outputs: true,
  pending_generation: true,
  profiles: true,
  release_date: true,
  revision: true,
  routing: true,
  state: true,
};

/** Wire-side key names of a `/v1/models` entry the SDK declares. */
export const MODEL_INFO_WIRE_FIELDS = Object.keys(
  MODEL_INFO_WIRE_FIELD_SET,
) as (keyof WireModelInfo)[];

/**
 * A single score entry from reranking.
 */
export interface ScoreEntry {
  /** ID of the item (from request or auto-generated) */
  itemId: string;
  /** Relevance score (higher = more relevant) */
  score: number;
  /** Position in sorted order (0 = most relevant) */
  rank: number;
}

export interface ScoreUsage {
  /** Post-truncation input tokens processed */
  inputTokens: number;
  /** Images processed across query-document pairs */
  images?: number;
  /** Content/template breakdown of `inputTokens`, when the reranker reports it */
  inputTokensDetails?: ScoreInputTokensDetails;
}

/**
 * Breakdown of score input tokens.
 */
export interface ScoreInputTokensDetails {
  /**
   * Caller text inside the scored pairs (query, post-truncation document and a
   * supplied instruction, each tokenized alone). The rest of `inputTokens` is
   * the reranker's prompt template.
   */
  contentTokens: number;
}

/**
 * Result of scoring items against a query.
 */
export interface ScoreResult {
  /** Model used for scoring */
  model?: string;
  /** Query ID (echoed from request if provided) */
  queryId?: string;
  /** Score entries, sorted by relevance (descending) */
  scores: ScoreEntry[];
  /** Authoritative usage when emitted by the score adapter */
  usage?: ScoreUsage;
  /** Request-scoped usage and settled debit, when supplied by the gateway. */
  request?: RequestMetadata;
}

/**
 * A single extracted entity (NER span).
 */
export interface Entity {
  /** The extracted text span */
  text: string;
  /** Entity type/label (e.g., "person", "organization") */
  label: string;
  /** Confidence score */
  score: number;
  /**
   * Start offset in the original text, counted in Unicode code points. `String.slice` counts
   * UTF-16 units; use `Array.from(text).slice(start, end).join("")` for text with emoji.
   */
  start?: number;
  /** End offset in the original text, counted in Unicode code points */
  end?: number;
  /** Bounding box [x, y, width, height] in pixels of the upright image, for image-based extraction */
  bbox?: number[];
}

/**
 * A relation triple between two entities.
 */
export interface Relation {
  /** Head entity text */
  head: string;
  /** Tail entity text */
  tail: string;
  /** Relation type label (e.g., "works_at", "founded_by") */
  relation: string;
  /** Confidence score */
  score: number;
}

/**
 * A text classification result.
 */
export interface Classification {
  /** Classification label (e.g., "positive", "negative") */
  label: string;
  /** Confidence score */
  score: number;
}

/**
 * A detected object with bounding box.
 */
export interface DetectedObject {
  /** Object class label (e.g., "person", "car") */
  label: string;
  /** Confidence score */
  score: number;
  /** Bounding box [x, y, width, height] in pixels of the upright image */
  bbox: number[];
}

/** Stable per-item extraction failure. */
export interface ExtractItemError {
  /** Stable extraction error code */
  code: string;
  /** Sanitized extraction error message */
  message: string;
}

/**
 * Result of extraction for a single item.
 */
export interface ExtractResult {
  /** Model identity returned by the server */
  model?: string;
  /** Item ID (echoed from request if provided) */
  id?: string;
  /** List of extracted entities */
  entities: Entity[];
  /** List of extracted relation triples */
  relations: Relation[];
  /** List of classification results */
  classifications: Classification[];
  /** List of detected objects */
  objects: DetectedObject[];
  /** Additional structured extraction data */
  data?: Record<string, unknown>;
  /** Stable per-item failure when extraction did not complete */
  error?: ExtractItemError;
  /** Request-scoped usage and settled debit, when supplied by the gateway. */
  request?: RequestMetadata;
}

/**
 * Information about a worker in the cluster.
 */
export interface WorkerInfo {
  /** Worker base URL */
  url: string;
  /** GPU type (e.g., "l4", "a100-80gb") */
  gpu: string;
  /** Number of GPUs on this worker */
  gpuCount: number;
  /** Number of worker GPU slots ready to receive work */
  readyGpuSlots: number;
  /** Whether the worker is healthy */
  healthy: boolean;
  /** Number of items in the worker's queue */
  queueDepth: number;
  /** Worker-local scheduler pending cost */
  pendingCost: number;
  /** Number of batches currently executing on the worker */
  inflightBatches: number;
  /** List of model names loaded on this worker */
  loadedModels: string[];
}

/**
 * Cluster capacity information returned by getCapacity().
 */
export interface CapacityInfo {
  /** Overall cluster status: "healthy", "degraded", "no_workers" */
  status: string;
  /** Number of healthy workers */
  workerCount: number;
  /** Number of GPUs available */
  gpuCount: number;
  /** Number of unique models loaded across all workers */
  modelsLoaded: number;
  /** Canonical machine profiles configured in the cluster */
  configuredGpuTypes: string[];
  /** Machine profiles currently running */
  liveGpuTypes: string[];
  /** List of worker details */
  workers: WorkerInfo[];
}

/**
 * Pool specification for creating resource pools.
 */
export interface PoolCreateSpec {
  /** Pool name (used in GPU param as "poolName/machineProfile") */
  name: string;
  /** Optional Helm/NATS queue namespace backing this logical pool. Defaults to "default"; non-default values must be declared under queueRouting.staticQueuePools. */
  queuePool?: string;
  /** Machine profile requirements for pool readiness, e.g., { l4: 2, "a100-40gb": 1 } */
  gpus?: Record<string, number>;
  /** Optional maximum assigned workers per machine profile */
  gpuCaps?: Record<string, number>;
}

/**
 * Optional arguments for `SIEClient.createPool`, mirroring the Python SDK's
 * `create_pool` keyword arguments (`bundle`, `minimum_worker_count`,
 * `pinned_models`).
 */
export interface CreatePoolOptions {
  /** Optional bundle filter. When set, only workers running this bundle will be assigned to the pool. */
  bundle?: string;
  /**
   * Per-pool warm floor (minimum machines kept warm). The gateway emits
   * canonical `sie.gateway.pool.warm_floor` telemetry; the collector exposes
   * `sie_gateway_pool_warm_floor` to KEDA. Defaults to 0 (scale to zero).
   */
  minimumWorkerCount?: number;
  /**
   * Model ids to keep loaded so the first request to them pays no cold
   * model-load. Each id must be a model the gateway already tracks and may be
   * profile-qualified ("model-name:profile_name"); unknown ids are rejected.
   */
  pinnedModels?: string[];
}

/**
 * Pool specification returned by the gateway.
 */
export interface PoolSpec {
  /** Pool name (used in GPU param as "poolName/machineProfile") */
  name: string;
  /** Helm/NATS queue namespace backing this logical pool */
  queue_pool?: string;
  /** Optional bundle constraint for this pool */
  bundle?: string | null;
  /** Machine profile requirements for pool readiness, e.g., { l4: 2, "a100-40gb": 1 } */
  gpus?: Record<string, number>;
  /** Optional maximum assigned workers per machine profile, as returned by the gateway */
  gpu_caps?: Record<string, number>;
  /** Optional TTL for dynamic pool leases */
  ttl_seconds?: number | null;
  /** Minimum workers kept warm for this pool */
  minimum_worker_count?: number;
  /** Models pinned for this pool */
  pinned_models?: string[];
}

/**
 * Pool status information.
 */
export interface PoolStatus {
  /** Pool state: "pending", "active", "expired" */
  state: string;
  /** Workers assigned to this pool */
  assignedWorkers: Array<{ name: string; url: string; gpu: string }>;
  /** Unix timestamp when pool was created */
  createdAt?: number;
  /** Unix timestamp of last lease renewal */
  lastRenewed?: number;
}

/**
 * Full pool information.
 */
export interface PoolInfo {
  /** Pool name */
  name: string;
  /** Pool specification */
  spec: PoolSpec;
  /** Pool status */
  status: PoolStatus;
}

// ---------------------------------------------------------------------------
// WebSocket Status Types
// ---------------------------------------------------------------------------

/**
 * Canonical model residency states. The runtime `MODEL_STATES` array is the
 * single source the `ModelState` type is derived from, so it can be checked
 * against the shared golden fixture (`packages/wire-fixtures/model_state.json`)
 * in CI. Includes `"failed"` (a terminal load-failure state) to stay in parity
 * with the Python SDK and server, which already carry it.
 */
export const MODEL_STATES = ["available", "loading", "loaded", "unloading", "failed"] as const;
export type ModelState = (typeof MODEL_STATES)[number];

export interface ClusterSummary {
  worker_count: number;
  gpu_count: number;
  models_loaded: number;
  total_qps: number;
}

/** Process diagnostics at observation time; grants no execution authority. */
export interface NumericalProcessInventory {
  observed_at_unix_ms: number;
  children: NumericalProcessObservation[];
}

export interface NumericalProcessObservation {
  child_index: number;
  status: "observed" | "incomplete" | "unavailable" | "invalid";
  snapshot?: NumericalProfileSnapshot | null;
}

export interface NumericalProfileSnapshot {
  runtime_instance_id: string | null;
  complete: boolean;
  profiles: NumericalProfileObservation[];
}

export interface NumericalProfileObservation {
  model_id: string;
  model_contract_sha256: string | null;
  local_identity: string | null;
  remote_contract_sha256?: string | null;
  remote_execution_sha256?: string | null;
  admission?: NumericalAdmissionObservation | null;
}

/** Local execution identities that current evidence covers for a model's remote profile. */
export interface NumericalAdmissionObservation {
  sha256: string;
  kind: "openai" | "sie";
  local_identities: string[];
  model_contract_sha256: string;
  outputs: string[];
  expires_at_unix_ms: number;
}

export interface ClusterWorkerInfo {
  url: string;
  gpu: string;
  healthy: boolean;
  queue_depth: number;
  loaded_models: string[];
  numerical_process_inventory?: NumericalProcessInventory;
}

export interface ModelSummary {
  name: string;
  state: ModelState;
  worker_count: number;
  gpu_types: string[];
  total_queue_depth: number;
}

export interface ServerInfo {
  version: string;
  uptime_seconds: number;
  /** @deprecated Always `""`. Removed no earlier than 0.15.0. */
  user: string;
  /** @deprecated Always `""`. Removed no earlier than 0.15.0. */
  working_dir: string;
  /** @deprecated Always `0`. Removed no earlier than 0.15.0. */
  pid: number;
}

export interface GPUMetrics {
  device: string;
  name: string;
  gpu_type: string;
  utilization_pct: number;
  memory_used_bytes: number;
  memory_total_bytes: number;
  memory_threshold_pct?: number;
}

export interface ModelConfig {
  hf_id: string;
  adapter: string;
  inputs: string[];
  outputs: string[];
  dims: Record<string, number | null>;
  max_sequence_length?: number;
  pooling?: string | null;
  normalize?: boolean;
  adapter_options_loadtime?: Record<string, unknown> | null;
  adapter_options_runtime?: Record<string, unknown> | null;
}

export interface ModelStatus {
  name: string;
  state: ModelState;
  device: string | null;
  memory_bytes: number;
  config: ModelConfig;
  queue_depth: number;
  queue_pending_items: number;
}

/**
 * Worker status snapshot. Request-rate and latency telemetry is exported
 * through the configured OTel destination instead of this message.
 */
export interface WorkerStatusMessage {
  timestamp: number;
  name: string;
  gpu: string;
  gpu_count: number;
  bundle: string;
  machine_profile: string;
  loaded_models: string[];
  server: ServerInfo;
  gpus: GPUMetrics[];
  models: ModelStatus[];
}

export interface ClusterStatusMessage {
  timestamp: number;
  cluster: ClusterSummary;
  workers: ClusterWorkerInfo[];
  models: ModelSummary[];
}

export type StatusMessage = WorkerStatusMessage | ClusterStatusMessage;

// ---------------------------------------------------------------------------
// Client Options
// ---------------------------------------------------------------------------

/**
 * Options for SIEClient constructor.
 */
export interface SIEClientOptions {
  /**
   * Per-attempt timeout in MILLISECONDS for receiving a response once the
   * request is sent (default: 180000, longer than the gateway's default 120 s
   * request deadline). A request that times out is never retried, because the
   * server may still be processing it. Connection establishment is bounded
   * by the runtime's own connect timeout. Must be above 0 and at most
   * 2147483647. Node's `fetch` itself ends a request after 300 s without an
   * answer.
   *
   * Note the unit: the Python SDK's equivalent knob (`read_timeout_s`, or
   * `timeout_s` for both phases) is in SECONDS, so a value ported verbatim is
   * off by 1000x. Prefer the unit-encoded `timeoutMs`, which reads identically
   * but names the unit.
   */
  timeoutMs?: number;
  /**
   * @deprecated Use `timeoutMs` — same unit (MILLISECONDS), clearer name.
   * Kept as a back-compatible alias. If both are set, `timeoutMs` wins.
   */
  timeout?: number;
  /** Default GPU type for all requests (e.g., "l4", "a100-80gb") */
  gpu?: string;
  /**
   * API key for authentication (sent as Bearer token). When omitted, the
   * `SIE_API_KEY` environment variable is used only if the base URL has the
   * same origin as `SIE_BASE_URL` (including when the base URL itself comes
   * from `SIE_BASE_URL`), or the SIE Serverless origin
   * (`https://api.superlinked.com`) while `SIE_BASE_URL` is unset.
   * Pass `""` to send no credential.
   */
  apiKey?: string;
  /**
   * Default for whether the SDK waits out transient "no capacity yet"
   * signals (each retry capped by `provisionTimeout`) or fails fast. The
   * signals this flag controls differ by operation, because generation
   * is non-idempotent while the encode/score/extract queue paths are
   * idempotent:
   *
   * - `503 PROVISIONING`, `503 MODEL_LOADING` and `503 RESOURCE_EXHAUSTED` —
   *   controlled by this flag on EVERY operation: `true` retries until
   *   `provisionTimeout` elapses (`RESOURCE_EXHAUSTED` additionally bounded
   *   by a fixed retry count); `false` throws `ProvisioningError`,
   *   `ModelLoadingError` or `ResourceExhaustedError` on the first signal.
   * - `504` gateway-result timeout and connect-time `SIEConnectionError`
   *   (`kind === "connect"`) — controlled by this flag on the idempotent
   *   encode/score/extract paths ONLY: retried when `true`, thrown when
   *   `false`. On the non-idempotent generate/chat paths a `504` and any
   *   connection failure after the request was sent are NEVER retried under
   *   any flag value — the request may already be executing, so a retry could
   *   double-bill a generation. A refused connection sent nothing and is
   *   retried when `true`.
   *
   * A read/pool `SIEConnectionError` (`kind === "timeout"`) is never
   * retried on any path. DNS name, TLS and certificate failures are
   * permanent (`kind === "other"`) and are not retried either.
   *
   * Default: `true`, matching the Python SDK's `wait_for_capacity=True`.
   * BREAKING (0.7): the default was previously `false` — pass `false`
   * explicitly to fail fast.
   */
  waitForCapacity?: boolean;
  /** Maximum time to wait for provisioning in milliseconds (default: 900000, matching the Python SDK) */
  provisionTimeout?: number;
  /**
   * `"forbid"` sends `X-SIE-Remote: forbid` with every model request, so no
   * request is served through a remote upstream. A model served locally
   * answers from local capacity, including `503 MODEL_LOADING` while it loads,
   * and a model served only remotely answers `400`. Omitted, the model's
   * routing policy decides. The setting applies to every call made with this
   * client.
   */
  remote?: "forbid";
}

/**
 * An OpenAI-shaped file object (`POST/GET /v1/files`). The
 * gateway emits `{id, object:"file", bytes, created_at, filename, purpose}`;
 * `status` / `expires_at` are the optional OpenAI fields surfaced
 * when the TTL-GC lands. Byte-for-byte OpenAI's `FileObject`.
 */
export interface File {
  id?: string;
  object?: string;
  bytes?: number;
  created_at?: number;
  filename?: string;
  purpose?: string;
  status?: string;
  expires_at?: number;
}

/** The listing envelope from `GET /v1/files` (OpenAI cursor page). */
export interface FileList {
  object?: string;
  data?: File[];
  first_id?: string | null;
  last_id?: string | null;
  has_more?: boolean;
}

/** The envelope from deleting a file (OpenAI `FileDeleted`). */
export interface FileDeleted {
  id?: string;
  object?: string;
  deleted?: boolean;
}

/** Per-batch request tally (OpenAI `request_counts`). */
export interface BatchRequestCounts {
  total?: number;
  completed?: number;
  failed?: number;
}

/**
 * An OpenAI-shaped batch object (`POST/GET /v1/batches`).
 * The gateway emits `{id, object:"batch", endpoint, input_file_id,
 * completion_window, status, output_file_id, error_file_id, created_at,
 * finished_at, request_counts, errors}`. The granular OpenAI
 * timestamps (`completed_at` etc.) are optional — a strict OpenAI SDK reads them
 * when the gateway surfaces them.
 */
export interface Batch {
  id?: string;
  object?: string;
  endpoint?: string;
  input_file_id?: string;
  completion_window?: string;
  status?: string;
  output_file_id?: string | null;
  error_file_id?: string | null;
  created_at?: number;
  finished_at?: number | null;
  in_progress_at?: number | null;
  completed_at?: number | null;
  failed_at?: number | null;
  expired_at?: number | null;
  cancelled_at?: number | null;
  request_counts?: BatchRequestCounts;
  errors?: unknown;
  metadata?: Record<string, unknown> | null;
}

/** The listing envelope from `GET /v1/batches` (OpenAI cursor page). */
export interface BatchList {
  object?: string;
  data?: Batch[];
  first_id?: string | null;
  last_id?: string | null;
  has_more?: boolean;
}

/**
 * Options for encode operation.
 */
export interface EncodeOptions {
  /** Output types to request: ["dense"], ["sparse"], ["dense", "sparse", "multivector"] */
  outputTypes?: OutputType[];
  /** Instruction prefix for instruction-tuned models */
  instruction?: string;
  /** Whether this is a query (for asymmetric models) */
  isQuery?: boolean;
  /** Output dtype for quantization */
  outputDtype?: OutputDType;
  /**
   * Runtime options forwarded to the server as `params.options`: `profile` to
   * select a named model profile, or adapter options such as `muvera`, `smve`
   * or `normalize`. `isQuery` wins over an `is_query` entry here. This is the
   * Python SDK's `options` keyword argument.
   */
  adapterOptions?: Record<string, unknown>;
  /** GPU type for this request (overrides client default) */
  gpu?: string;
  /** Whether to wait for capacity (overrides client default) */
  waitForCapacity?: boolean;
}

/**
 * Options for score operation.
 */
export interface ScoreOptions {
  /** Instruction for instruction-tuned rerankers */
  instruction?: string;
  /**
   * Runtime options forwarded to the server as `options`, such as `profile`
   * to select a named model profile. This is the Python SDK's `options`
   * keyword argument.
   */
  adapterOptions?: Record<string, unknown>;
  /** GPU type for this request */
  gpu?: string;
  /** Whether to wait for capacity */
  waitForCapacity?: boolean;
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

/** Reason the generation terminated. */
export type FinishReason = "stop" | "length" | "cancelled" | "content_filter" | "error";

/**
 * Token usage for a single generation call.
 *
 * `creditsCharged`/`rateBookVersion` ride the same block on a settled response.
 * An explicit `0` is a settlement that cost nothing; nothing here is ever an
 * estimate or a fabricated zero. Absence means this block did not carry the
 * charge, NOT that nothing was charged — read `RequestMetadata.creditsDebited`,
 * which also covers responses whose body the gateway left untouched.
 */
export interface GenerationUsage {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  images?: number;
  /** Prompt tokens served from the engine's prefix cache instead of being prefilled. */
  cachedPromptTokens?: number;
  /** Completion tokens the model spent on reasoning; included in `completionTokens`. */
  reasoningTokens?: number;
  creditsCharged?: number;
  rateBookVersion?: string;
  /** `creditsCharged` with up to six decimals, such as `"0.140000"`, when reported. */
  creditsChargedDecimal?: string;
}

interface GrammarMetadata {
  /** Optional schema/grammar label used by structured-output backends. */
  label?: string | null;
  /** Optional strictness hint for structured-output backends. */
  strict?: boolean | null;
}

/** Constrain native generation to a JSON Schema. */
export type JsonSchemaGrammar = GrammarMetadata & {
  json_schema: Record<string, unknown>;
  regex?: never;
  ebnf?: never;
};

/** Constrain native generation to a regular expression. */
export type RegexGrammar = GrammarMetadata & {
  json_schema?: never;
  regex: string;
  ebnf?: never;
};

/** Constrain native generation to an EBNF grammar. */
export type EbnfGrammar = GrammarMetadata & {
  json_schema?: never;
  regex?: never;
  ebnf: string;
};

/** Native structured-output grammar. Exactly one grammar variant is set. */
export type GenerateGrammar = JsonSchemaGrammar | RegexGrammar | EbnfGrammar;

/** Options for the generate operation. */
export interface GenerateOptions {
  /** Hard cap on output tokens. Required. */
  maxNewTokens: number;
  /** Optional native image inputs rendered with the prompt for vision-capable models. */
  images?: (ImageInput | ImageWireFormat)[];
  /** Sampling temperature. */
  temperature?: number;
  /** Nucleus sampling cutoff. */
  topP?: number;
  /** Optional list of stop strings. */
  stop?: string[];
  /** OpenAI-compatible frequency penalty in [-2, 2]. */
  frequencyPenalty?: number;
  /** OpenAI-compatible presence penalty in [-2, 2]. */
  presencePenalty?: number;
  /**
   * Native structured-output grammar.
   *
   * The broad record arm preserves the pre-existing SDK input contract for
   * callers that keep valid grammar objects in `Record<string, unknown>`
   * variables. The SDK still validates the exact three-arm shape at runtime.
   */
  grammar?: GenerateGrammar | Record<string, unknown>;
  /**
   * Optional per-request sampling seed. Must be a JavaScript safe integer
   * (-(2^53 - 1) through 2^53 - 1) so JSON serialization preserves it exactly.
   * Reproducibility depends on the active backend and deployment configuration.
   */
  seed?: number;
  /** Token-id-to-bias map. */
  logitBias?: Record<string, number>;
  /** Stable request routing key. */
  routingKey?: string;
  /** Prompt cache affinity key. */
  promptCacheKey?: string;
  /** Opaque privacy-preserving safety identifier. */
  safetyIdentifier?: string;
  /**
   * Served LoRA adapter name. Explicit `null` and omission both select the
   * base model: generation applies no profile default adapter.
   */
  loraAdapter?: string | null;
  /**
   * Governed generation runtime options forwarded as `options`. Typed native
   * fields still win when both surfaces provide the same sampler control.
   */
  adapterOptions?: Record<string, unknown>;
  /** GPU type / pool spec, e.g. ``"l4"`` or ``"eval-bench/l4"``. */
  gpu?: string;
  /** Auto-retry under provisioning. */
  waitForCapacity?: boolean;
  /**
   * Milliseconds to wait for the response once the request is sent, for this
   * call only (for a stream, until it opens). Defaults to the client's
   * `timeoutMs`. Set it to at least the model profile's `overall_timeout_s`
   * for long buffered generations. A timeout is never retried.
   */
  timeoutMs?: number;
}

/** Options for streaming native generation. */
export interface StreamGenerateOptions extends GenerateOptions {
  /** Include per-token log probabilities in streamed chunks. */
  logprobs?: boolean;
  /** Number of alternate token log probabilities to return, in [0, 20]. */
  topLogprobs?: number;
}

/** Aggregated generation result. */
export interface GenerateResult {
  /** Model id the gateway dispatched to. */
  model: string;
  /** Full generated text (concatenation of all streamed deltas). */
  text: string;
  /** Termination reason. */
  finishReason: FinishReason;
  /** Prompt / completion / total token counts. */
  usage: GenerationUsage;
  /** Worker-generated attempt id. */
  attemptId?: string;
  /** Time-to-first-token in milliseconds. */
  ttftMs?: number;
  /** Average time per output token in milliseconds. */
  tpotMs?: number;
  /** Request-scoped usage and settled debit, when supplied by the gateway. */
  request?: RequestMetadata;
}

// ---------------------------------------------------------------------------
// Chat completions (OpenAI-compatible) — /v1/chat/completions
// ---------------------------------------------------------------------------

/**
 * A single message in a chat completion request.
 *
 * Accepted roles: `system`, `user`, `assistant`, `tool`, `developer`. The
 * gateway normalises `developer` → `system` before forwarding to the worker
 * (the OpenAI 2024-08 rename — most chat templates only have `system`).
 *
 * `content` may be a string OR an array of typed content parts. The gateway
 * concatenates `text` / `input_text` parts; `image_url` / `input_image` parts
 * carrying a base64 `data:` URI are accepted for vision-capable generation
 * models (non-vision/encode-only models reject with `400 unsupported_field`;
 * remote (non-`data:`) URLs reject with `400 invalid_request`). See
 * `packages/sie_gateway/src/openapi.rs` and `proxy.rs::chat_params_from_json`
 * for the canonical accepted subset.
 */
export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool" | "developer";
  content: string | ChatContentPart[] | null;
  name?: string;
  /** Required when `role === "tool"`. */
  tool_call_id?: string;
  /** Populated by the model when calling tools (assistant turns only). */
  tool_calls?: ToolCall[];
  /**
   * The model's reasoning on a response message. Present only when the
   * request set `include_reasoning` and the model produced any.
   */
  reasoning_content?: string;
}

/**
 * One content part inside a multimodal `messages[*].content` array. Text parts
 * (`text` / `input_text`) are concatenated; image parts (`image_url` /
 * `input_image`) carry a base64 `data:` URI and are accepted for vision-capable
 * generation models. One `video_url` part per request (a base64
 * `data:video/<subtype>;base64,...` MP4/MOV, WebM/Matroska, or AVI container)
 * is accepted for models that declare video input.
 */
export type ChatContentPart =
  | { type: "text"; text: string }
  | { type: "input_text"; text: string }
  | { type: "image_url"; image_url: { url: string } }
  | { type: "input_image"; image_url: string | { url: string } }
  | { type: "video_url"; video_url: { url: string } };

/** A tool call emitted by the model. */
export interface ToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
}

/** A tool the model is allowed to call. */
export interface ToolSpec {
  type: "function";
  function: {
    name: string;
    description?: string;
    /** JSON Schema describing the function arguments. */
    parameters?: Record<string, unknown>;
  };
}

/** Tool-routing directive. */
export type ToolChoice =
  | "auto"
  | "none"
  | "required"
  | { type: "function"; function: { name: string } };

/** Structured-output `response_format` envelope. */
export interface ResponseFormat {
  type: "json_schema" | "json_object" | "text";
  /** JSON Schema body when `type === "json_schema"`. */
  json_schema?: unknown;
}

/** OpenAI-compatible chat-completion finish reason. */
export type ChatFinishReason = "stop" | "length" | "tool_calls" | "content_filter" | null;

/**
 * Request body for `chatCompletions` / `streamChatCompletions`.
 *
 * Field names are snake_case (the wire shape) so the SDK can hand the object
 * to `JSON.stringify` without further translation. SIE-specific routing
 * fields (`routing_key`, `prompt_cache_key`) match the gateway schema in
 * `packages/sie_gateway/src/openapi.rs`.
 *
 * The gateway honours: `model`, `messages`, `max_tokens` /
 * `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `stop`, `stream`,
 * `stream_options`, `tools`, `tool_choice`, `parallel_tool_calls`,
 * `response_format`, `schema_in_prompt`, `frequency_penalty`, `presence_penalty` (each in
 * `[-2, 2]`), `repetition_penalty`, `n`, `best_of`, `logprobs`,
 * `top_logprobs`, `logit_bias`, `seed`, `user`, `safety_identifier`,
 * `lora_adapter`, `routing_key`, and `prompt_cache_key`. Unknown fields
 * are rejected with `400 unsupported_field`.
 */
export interface ChatCompletionRequest {
  model: string;
  messages: ChatMessage[];
  /** Legacy alias; the gateway prefers `max_completion_tokens` when both set. */
  max_tokens?: number;
  max_completion_tokens?: number;
  temperature?: number;
  top_p?: number;
  /**
   * Non-OpenAI sampling knob (vLLM / SGLang). Integer `>= 1`; absent →
   * sampler default (top-k disabled).
   */
  top_k?: number;
  /**
   * Non-OpenAI repetition penalty (SGLang). Float in `(0.0, 2.0]`; `1.0`
   * means no penalty. Absent → sampler default.
   */
  repetition_penalty?: number;
  /** Single stop string or list of stop strings. */
  stop?: string | string[];
  /** Set to `true` to use `streamChatCompletions`. `chatCompletions` rejects this. */
  stream?: boolean;
  /** Streaming-only: ask the server to emit a final usage-only chunk before `[DONE]`. */
  stream_options?: { include_usage?: boolean };
  tools?: ToolSpec[];
  tool_choice?: ToolChoice;
  /** OpenAI parallel-tool-calls toggle (default `true`). */
  parallel_tool_calls?: boolean;
  response_format?: ResponseFormat;
  /**
   * SIE extension. A `json_schema` response format constrains decoding and is
   * also shown to the model. `false` leaves the prompt as sent; the grammar
   * still applies. Absent, the serving profile decides (default on).
   */
  schema_in_prompt?: boolean;
  /**
   * SIE extension. `true` makes the model's reasoning public as
   * `reasoning_content` on the message and, when streaming, on each delta.
   * A model whose configuration declares no reasoning answers the field with
   * nothing. Absent or `false` keeps reasoning private; `usage` is unchanged.
   */
  include_reasoning?: boolean;
  /** Accepted in the OpenAI range [-2, 2]; out-of-range values are rejected. */
  frequency_penalty?: number;
  presence_penalty?: number;
  /**
   * Multi-candidate count. Default `1`. `n > 1 && stream === true` is
   * rejected by the gateway with 400.
   */
  n?: number;
  /**
   * Generate this many candidates and return the top `n` by cumulative
   * logprob. Range `[1, 128]`; requires `best_of >= n` and `stream: false`.
   */
  best_of?: number;
  /**
   * `true` requests per-token log-probabilities on each chunk / on the
   * aggregate response. Required when `top_logprobs > 0`.
   */
  logprobs?: boolean;
  /**
   * How many alternate-token logprobs to return per position. Range
   * `[0, 20]` per the OpenAI spec; implies `logprobs: true` when `> 0`.
   */
  top_logprobs?: number;
  /**
   * `{token_id: bias_float}` map. Gateway validates per-value range
   * `[-100, 100]` and caps map size.
   */
  logit_bias?: Record<string, number>;
  /**
   * Optional per-request sampling seed. Must be a JavaScript safe integer
   * (`-(2^53 - 1)` through `2^53 - 1`) so the caller's integer is represented
   * exactly. The SDK throws `RangeError` before network I/O for invalid values.
   * Reproducibility depends on the active backend and deployment configuration.
   */
  seed?: number;
  /**
   * OpenAI's free-text end-user identifier. Accepted and logged at debug
   * level by the gateway.
   */
  user?: string;
  /**
   * OpenAI's free-text safety-tier identifier (replacement for `user` on
   * safety-sensitive accounts). Accepted but intentionally not logged.
   */
  safety_identifier?: string;
  /**
   * Multi-LoRA: served-name of the adapter to apply on the worker (SIE
   * extension). A non-empty string selects an adapter; explicit `null` and
   * omission both select the base model, because chat applies no profile
   * default adapter (unlike the `lora_adapter` option of encode, score and
   * extract). Unknown names are rejected by the gateway with 400
   * `unknown_lora`.
   */
  lora_adapter?: string | null;
  /** SIE-native routing affinity hint. */
  routing_key?: string;
  /** SIE-native prompt-cache hint. */
  prompt_cache_key?: string;
}

/**
 * Token usage block (snake_case, matches the wire shape).
 *
 * On a settled managed response this block also carries the exact committed
 * debit and the immutable book that rated it (#2434) — including on the
 * terminal chunk of a stream that opted into `stream_options.include_usage`,
 * which is the only place a streamed request can report what it cost. An
 * explicit `0` is a settlement that cost nothing; nothing here is ever an
 * estimate or a fabricated zero.
 *
 * Absence means this block did not carry the charge, NOT that nothing was
 * charged. On a buffered call read `RequestMetadata.creditsDebited`. On a
 * stream there is no header to fall back to: without
 * `stream_options.include_usage` there is no usage chunk at all, and a stream
 * whose terminal settle did not commit in time reports its tokens without a
 * charge rather than guessing one. On SIE Cloud, `GET /v1/usage` returns the
 * account balance to an API key.
 */
export interface ChatUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  images?: number;
  /** Omitted when the serving engine does not report prefix-cache hits. */
  prompt_tokens_details?: { cached_tokens: number };
  /**
   * Completion tokens the model spent on reasoning, included in
   * `completion_tokens`. Reported whether or not the request set
   * `include_reasoning`; omitted when the count is unknown.
   */
  completion_tokens_details?: { reasoning_tokens: number };
  credits_charged?: number;
  rate_book_version?: string;
  /** `credits_charged` with up to six decimals, such as `"0.140000"`, when reported. */
  credits_charged_decimal?: string;
}

/** A single choice in a `ChatCompletion` (non-streaming). */
export interface ChatChoice {
  index: number;
  message: ChatMessage;
  finish_reason: ChatFinishReason;
  logprobs: null;
}

/** Non-streaming response from `chatCompletions`. */
export interface ChatCompletion {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  system_fingerprint: string | null;
  choices: ChatChoice[];
  usage: ChatUsage;
  /** Request-scoped usage and settled debit, when supplied by the gateway. */
  request?: RequestMetadata;
}

/** Incremental delta emitted on each streaming chunk. */
export interface ChatDelta {
  /** First chunk only, per the OpenAI streaming contract. */
  role?: "assistant";
  content?: string;
  tool_calls?: ToolCallDelta[];
  /** Reasoning delta, present only when the request set `include_reasoning`. */
  reasoning_content?: string;
}

/** Partial tool-call materialised across multiple streaming chunks. */
export interface ToolCallDelta {
  index: number;
  id?: string;
  type?: "function";
  function?: { name?: string; arguments?: string };
}

/** A single choice in a streaming `ChatCompletionChunk`. */
export interface ChatChunkChoice {
  index: number;
  delta: ChatDelta;
  finish_reason: ChatFinishReason;
  logprobs: null;
}

/** Typed terminal error carried by a generation SSE chunk. */
export interface GenerationChunkError {
  code: string;
  message: string;
  type?: string;
  param?: string | null;
  /** Authoritative retry hint for RESOURCE_EXHAUSTED, in seconds. */
  retry_after_s?: number | null;
}

/**
 * One SSE event from `streamChatCompletions`.
 *
 * The terminal-usage chunk (emitted when `stream_options.include_usage` is
 * `true`) sets `choices: []` and populates `usage`.
 */
export interface ChatCompletionChunk {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
  system_fingerprint: string | null;
  choices: ChatChunkChoice[];
  usage?: ChatUsage;
  /** Gateway correlation id carried in-band on terminal errors. */
  request_id?: string;
  /** Populated when the worker / gateway errored mid-stream. */
  error?: GenerationChunkError;
}

/**
 * Per-call options for `chatCompletions` and `responses` controlling the
 * pre-execution provisioning / retry loop. The request body itself is the
 * separate {@link ChatCompletionRequest} or {@link ResponseRequest} argument;
 * these knobs only govern HOW the SDK talks to the gateway, not WHAT it asks
 * for.
 *
 * All fields are optional and fall back to the client-level defaults
 * (`waitForCapacity`, `provisionTimeout`) when omitted.
 */
export interface ChatCompletionOptions {
  /**
   * Controls `503 PROVISIONING`, `503 MODEL_LOADING`,
   * `503 RESOURCE_EXHAUSTED` and a refused connection: when `true`, retry
   * until `provisionTimeoutMs` elapses (`RESOURCE_EXHAUSTED` additionally
   * bounded by a fixed retry count); when `false`, the first one throws its
   * typed error.
   *
   * `504` gateway timeouts and connection failures after the request was sent
   * are ALWAYS terminal — never retried under any flag value — because the
   * request may already be executing and a retry could double-bill a
   * generation.
   *
   * Defaults to the client's `waitForCapacity` (true unless the
   * constructor opted out).
   */
  waitForCapacity?: boolean;
  /**
   * Total cumulative wall-clock budget (ms) for provisioning retries.
   * Independent of the per-attempt `timeout`. Defaults to the client's
   * `provisionTimeout` (typically 15 minutes).
   */
  provisionTimeoutMs?: number;
  /**
   * Milliseconds to wait for the response once the request is sent, for this
   * call only. Defaults to the client's `timeoutMs`. A timeout is never
   * retried.
   */
  timeoutMs?: number;
}

// ---------------------------------------------------------------------------
// Responses (OpenAI-compatible) — /v1/responses
// ---------------------------------------------------------------------------

/** One text content part of a Responses input message or tool output. */
export interface ResponseInputText {
  type: "input_text" | "output_text" | "text";
  text: string;
}

/**
 * One image content part of a user message or tool output. `image_url` is a
 * base64 `data:` URI; remote URLs and file ids are rejected. `detail` is
 * accepted and ignored.
 */
export interface ResponseInputImage {
  type: "input_image";
  image_url: string;
  detail?: "auto" | "low" | "high";
}

/** Content part of a Responses input message or tool output. */
export type ResponseInputContent = ResponseInputText | ResponseInputImage;

/** Status of a Responses output item. */
export type ResponseItemStatus = "in_progress" | "completed" | "incomplete";

/**
 * One message of a stateless Responses conversation. `input_image` parts are
 * accepted on user messages only.
 */
export interface ResponseInputMessage {
  type?: "message";
  role: "system" | "user" | "assistant" | "developer";
  content: string | ResponseInputContent[];
}

/** A function tool call, returned as an output item and replayed as an input item. */
export interface ResponseFunctionCall {
  type: "function_call";
  call_id: string;
  name: string;
  arguments: string;
  id?: string;
  status?: ResponseItemStatus;
}

/** A custom tool call, returned as an output item and replayed as an input item. */
export interface ResponseCustomToolCall {
  type: "custom_tool_call";
  call_id: string;
  name: string;
  input: string;
  id?: string;
  status?: ResponseItemStatus;
}

/** The result of a function tool call, sent back as an input item. */
export interface ResponseFunctionCallOutput {
  type: "function_call_output";
  call_id: string;
  output: string | ResponseInputContent[];
}

/** The result of a custom tool call, sent back as an input item. */
export interface ResponseCustomToolCallOutput {
  type: "custom_tool_call_output";
  call_id: string;
  output: string | ResponseInputContent[];
}

/** One text content part of a Responses output message. */
export interface ResponseOutputText {
  type: "output_text";
  text: string;
  annotations: unknown[];
}

/** One assistant message output item; may also be replayed as an input item. */
export interface ResponseOutputMessage {
  type: "message";
  id: string;
  role: "assistant";
  status: ResponseItemStatus;
  content: ResponseOutputText[];
}

/** One item of `ResponseResult.output`. */
export type ResponseOutputItem =
  | ResponseOutputMessage
  | ResponseFunctionCall
  | ResponseCustomToolCall;

/** One item of a Responses `input` array. */
export type ResponseInputItem =
  | ResponseInputMessage
  | ResponseOutputMessage
  | ResponseFunctionCall
  | ResponseFunctionCallOutput
  | ResponseCustomToolCall
  | ResponseCustomToolCallOutput;

/**
 * A function tool the model may call. `strict: true` makes the server
 * validate the call's arguments against `parameters`; an omitted `strict` is
 * not strict.
 */
export interface ResponseFunctionTool {
  type: "function";
  name: string;
  description?: string;
  /** JSON Schema describing the function arguments. */
  parameters?: Record<string, unknown>;
  strict?: boolean | null;
}

/**
 * A custom tool whose call carries one free-text `input`. `format` is
 * accepted and not enforced.
 */
export interface ResponseCustomTool {
  type: "custom";
  name: string;
  description?: string;
  format?: Record<string, unknown>;
}

/** A tool definition accepted by `tools`. */
export type ResponseTool = ResponseFunctionTool | ResponseCustomTool;

/** A `tool_choice` value: a mode, or one declared function or custom tool. */
export type ResponseToolChoice =
  | "auto"
  | "none"
  | "required"
  | { type: "function" | "custom"; name: string };

/**
 * Reasoning configuration. `effort` is forwarded as the chat
 * `reasoning_effort` and checked against the model's advertised values
 * (`ModelReasoning.effort`).
 */
export interface ResponseReasoning {
  effort?: string | null;
}

/** Structured-output format of `text.format`. */
export type ResponseTextFormat =
  | { type: "text" }
  | { type: "json_object" }
  | {
      type: "json_schema";
      name: string;
      schema: Record<string, unknown>;
      strict?: boolean;
      description?: string;
    };

/** Text output configuration. */
export interface ResponseTextConfig {
  format?: ResponseTextFormat;
}

/**
 * Request body for `responses` / `streamResponses`.
 *
 * Field names are snake_case (the wire shape). The gateway serves Responses
 * statelessly as a translation onto chat completions: send the whole
 * conversation in `input` every turn, including earlier output items and the
 * tool results that answer them. Stored responses, background mode and hosted
 * tools are refused.
 */
export interface ResponseRequest {
  model: string;
  /** A raw prompt string or typed input items. */
  input: string | ResponseInputItem[];
  /** System text placed before any leading system or developer messages. */
  instructions?: string | null;
  max_output_tokens?: number;
  temperature?: number;
  top_p?: number;
  /**
   * Optional per-request sampling seed. Must be a JavaScript safe integer;
   * the SDK throws `RangeError` before network I/O for invalid values.
   */
  seed?: number;
  /** Set to `true` to use `streamResponses`. `responses` rejects this. */
  stream?: boolean;
  tools?: ResponseTool[];
  tool_choice?: ResponseToolChoice;
  /** Parallel tool calls toggle (default `true`). */
  parallel_tool_calls?: boolean;
  reasoning?: ResponseReasoning | null;
  text?: ResponseTextConfig | null;
  metadata?: Record<string, string>;
  prompt_cache_key?: string;
  /** End-user identifier. */
  user?: string;
  /** Opaque safety identifier; accepted but not logged. */
  safety_identifier?: string;
}

/** Token usage of a Responses result. */
export interface ResponseUsage {
  input_tokens: number;
  input_tokens_details?: { cached_tokens: number };
  output_tokens: number;
  output_tokens_details?: { reasoning_tokens: number };
  total_tokens: number;
}

/**
 * A Responses result. Returned by `responses` and carried by the lifecycle
 * events of `streamResponses`, where `status` is `"in_progress"`, `output` is
 * empty and `usage` is `null` until the terminal event.
 */
export interface ResponseResult {
  id: string;
  object: "response";
  created_at: number;
  model: string;
  status: "in_progress" | "completed" | "incomplete" | "failed";
  incomplete_details: { reason: "max_output_tokens" | "content_filter" } | null;
  error: { code: string; message: string } | null;
  store: boolean;
  parallel_tool_calls: boolean;
  tool_choice: ResponseToolChoice;
  output: ResponseOutputItem[];
  usage: ResponseUsage | null;
  /** Request-scoped usage and settled debit, when supplied by the gateway. */
  request?: RequestMetadata;
}

/**
 * A stream event carrying the whole response object.
 * `response.completed` and `response.incomplete` end the stream.
 */
export interface ResponseLifecycleEvent {
  type: "response.created" | "response.in_progress" | "response.completed" | "response.incomplete";
  sequence_number: number;
  response: ResponseResult;
}

/** An output item opened (`added`) or finished (`done`). */
export interface ResponseOutputItemEvent {
  type: "response.output_item.added" | "response.output_item.done";
  sequence_number: number;
  output_index: number;
  item: ResponseOutputItem;
}

/** A message content part opened (`added`) or finished (`done`). */
export interface ResponseContentPartEvent {
  type: "response.content_part.added" | "response.content_part.done";
  sequence_number: number;
  item_id: string;
  output_index: number;
  content_index: number;
  part: ResponseOutputText;
}

/** Incremental message text. */
export interface ResponseOutputTextDeltaEvent {
  type: "response.output_text.delta";
  sequence_number: number;
  item_id: string;
  output_index: number;
  content_index: number;
  delta: string;
}

/** The complete message text. */
export interface ResponseOutputTextDoneEvent {
  type: "response.output_text.done";
  sequence_number: number;
  item_id: string;
  output_index: number;
  content_index: number;
  text: string;
}

/** Incremental function call arguments. */
export interface ResponseFunctionCallArgumentsDeltaEvent {
  type: "response.function_call_arguments.delta";
  sequence_number: number;
  item_id: string;
  output_index: number;
  delta: string;
}

/** The complete function call arguments. */
export interface ResponseFunctionCallArgumentsDoneEvent {
  type: "response.function_call_arguments.done";
  sequence_number: number;
  item_id: string;
  output_index: number;
  arguments: string;
}

/** The decoded custom tool call input, emitted once when the call ends. */
export interface ResponseCustomToolCallInputDeltaEvent {
  type: "response.custom_tool_call_input.delta";
  sequence_number: number;
  item_id: string;
  output_index: number;
  delta: string;
}

/** The complete custom tool call input. */
export interface ResponseCustomToolCallInputDoneEvent {
  type: "response.custom_tool_call_input.done";
  sequence_number: number;
  item_id: string;
  output_index: number;
  input: string;
}

/**
 * One event yielded by `streamResponses`. A `response.failed` event is never
 * yielded: the SDK throws `SIEStreamError` instead.
 */
export type ResponseStreamEvent =
  | ResponseLifecycleEvent
  | ResponseOutputItemEvent
  | ResponseContentPartEvent
  | ResponseOutputTextDeltaEvent
  | ResponseOutputTextDoneEvent
  | ResponseFunctionCallArgumentsDeltaEvent
  | ResponseFunctionCallArgumentsDoneEvent
  | ResponseCustomToolCallInputDeltaEvent
  | ResponseCustomToolCallInputDoneEvent;

// ---------------------------------------------------------------------------
// Streaming generate — /v1/generate/{model} with stream:true
// ---------------------------------------------------------------------------

/**
 * One SSE event from `streamGenerate`.
 *
 * SIE-native shape — see `packages/sie_gateway/src/handlers/sse.rs`
 * (`build_generate_chunk_event`). `usage` and `ttft_ms` only land on the
 * terminal chunk; `error` is populated when generation failed mid-stream
 * (handled by throwing `SIEStreamError`, never yielded).
 */
export interface GenerateChunk {
  request_id: string;
  seq: number;
  text_delta: string;
  /** Per-token log probabilities aligned with `text_delta`. */
  logprobs?: Array<Record<string, unknown>>;
  done: boolean;
  finish_reason?: "stop" | "length" | "cancelled" | "error";
  usage?: ChatUsage;
  /** Time-to-first-token, milliseconds. Terminal chunk only. */
  ttft_ms?: number;
  /**
   * Worker-origin execution identity, only on a successful terminal chunk.
   * Optional complete pair with execution_binding_sha256; both are lowercase
   * 64-hex SHA-256 digests. Older or self-hosted deployments may omit both.
   */
  execution_identity_sha256?: string;
  /** Worker-origin execution binding, with the same terminal complete-pair contract. */
  execution_binding_sha256?: string;
  /** Populated when the worker / gateway errored mid-stream. */
  error?: GenerationChunkError;
}

/**
 * Options for extract operation.
 */
export interface ExtractOptions {
  /**
   * Labels to extract or classify against (e.g., ["person", "organization"]).
   * Omit for models that take none, such as OCR, document parsing, speech to
   * text, and typed-decision models driven by `outputSchema`.
   */
  labels?: string[];
  /** JSON schema, or a typed-decision question mapping, for structured output */
  outputSchema?: Record<string, unknown>;
  /** Task instruction for models trained to follow one */
  instruction?: string;
  /**
   * Minimum confidence (0-1), sent as the `threshold` runtime option in
   * `params.options`. Wins over a `threshold` entry in `adapterOptions`.
   */
  threshold?: number;
  /** GPU type for this request */
  gpu?: string;
  /** Whether to wait for capacity */
  waitForCapacity?: boolean;
  /**
   * Runtime options forwarded to the server as `params.options`: `profile`
   * to select a named model profile, or adapter options such as
   * `{ overflow_policy: "error" }` for gliclass token-budget control. This is
   * the Python SDK's `options` keyword argument.
   */
  adapterOptions?: Record<string, unknown>;
}

// ---------------------------------------------------------------------------
// Utility Types
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cost-estimate dry run (`POST /v1/estimate`, #2435)
// ---------------------------------------------------------------------------

/**
 * One priced dimension's exact rational rate from the active rate book.
 *
 * Credits are integers, so rates are exact rationals rather than floats:
 * `rate_numerator / rate_denominator` credits per unit. If you re-derive a
 * total client-side, multiply and round ONCE — never per unit.
 *
 * Wire-shaped (snake_case) like {@link JobPreflight}: this is the gateway's
 * `ReservationPlan` projection, echoed verbatim.
 */
export interface AppliedRate {
  unit: string;
  rate_numerator: number;
  rate_denominator: number;
}

/**
 * The USD price of one credit as an exact reduced rational.
 *
 * Both halves are decimal strings so a float JSON reader cannot round them:
 * `{ numerator: "1", denominator: "100000" }` is $0.00001 per credit.
 */
export interface UsdPerCredit {
  numerator: string;
  denominator: string;
}

/** The rate-book row set a request is priced under. */
export interface RateIdentity {
  model: string;
  profile: string;
  operation: string;
  region: string;
}

/**
 * A dispatch-free quote from `POST /v1/estimate`.
 *
 * The gateway prices the request through the SAME reservation planner the
 * metered path runs, against the SAME active rate book, and returns the plan
 * instead of holding it — no dispatch, no reservation, no credits consumed.
 *
 * `estimated_credits` is the CONSERVATIVE ceiling the live path would hold.
 * Settlement bills the worker-authoritative counts against that plan and
 * releases the remainder, so the real charge is at most this number.
 *
 * `minimum_billed_units` is present only for duration-priced identities. On a
 * sealed custom lane (`gpu_second`) a dry run cannot know the request's
 * duration: there the quote is a rate card — `applied_rates` plus this
 * per-request floor — and `unit_ceilings` is the whole-window hold, not a
 * prediction. On a measured `audio_ms` identity it is the minimum billed audio
 * duration: a request settles at least this many milliseconds of accepted
 * audio, so below it the rate is a per-started-window price and above it a
 * duration price. `estimate_basis` says which of these you are reading.
 */
export interface CostEstimate {
  endpoint: string;
  identity: RateIdentity;
  estimated_credits: number;
  /** `estimated_credits` with up to six decimals, such as `"0.140000"`, when reported. */
  estimated_credits_decimal?: string;
  unit_ceilings: Record<string, number>;
  applied_rates: AppliedRate[];
  rate_book_version: string;
  rate_book_sha256: string;
  rounding_rule: string;
  estimate_basis: string;
  minimum_billed_units?: Record<string, number> | null;
  /** The USD price of one credit under the rate book that priced the quote, when the gateway reports it (SIE Cloud does). */
  usd_per_credit?: UsdPerCredit;
}

// ---------------------------------------------------------------------------
// Model recommendation (`POST /v1/recommend`)
// ---------------------------------------------------------------------------

/** Options for `SIEClient.recommend`. */
export interface RecommendOptions {
  /**
   * Exact locale code of the language you want output in, e.g. `"ja_JP"`.
   *
   * When the release compared the family's choices for that language, `best`
   * is that language's winner and the answer adds `target_language` and
   * `language_evidence_ref`. Any other value, including another spelling such
   * as `"ja-JP"`, returns the answer you would get without it. Omit it for the
   * language-independent answer.
   */
  targetLanguage?: string;
  /** Per-call timeout override in milliseconds. */
  timeout?: number;
}

/**
 * One tier's pick for a task family, with the evidence behind it.
 *
 * Wire-shaped (snake_case) like {@link CostEstimate}: the gateway's answer,
 * returned verbatim.
 */
export interface RecommendedChoice {
  /** `fast`, `smart`, or `single`. */
  intent: string;
  model: string;
  /** The string to send as `model`, including any `:profile` suffix. */
  runtime_id: string;
  profile: string;
  /** The short name to send instead of the runtime id, when one is seeded. */
  alias?: string | null;
  available?: boolean;
  quality_ref?: string | null;
  performance_ref?: string | null;
  measurement_status?: string | null;
  /**
   * Whether a committed target floor guards the cited number.
   *
   * A cited measurement with no floor is a real number that nothing protects
   * from silently regressing. `false` does not mean unmeasured; it means
   * unguarded.
   */
  evidence_guarded?: boolean;
}

/** The answer for one task family (`POST /v1/recommend`). */
export interface Recommendation {
  task: string;
  label: string;
  /**
   * `ranked` | `curated` | `no_evidence`.
   *
   * `ranked` means two or more choices were measured on the same benchmark.
   * `curated` means evidence exists but no two choices share one, so the order
   * is the catalog's judgement rather than a measurement. `no_evidence` means
   * the family cites no measurements at all.
   */
  basis: string;
  shared_benchmarks: string[];
  /** The lowest-latency pick, when the family has a serveable one. */
  fast?: RecommendedChoice;
  /**
   * The highest-quality pick, or the sole pick of a single-choice family.
   * Absent when this release can serve neither.
   */
  best?: RecommendedChoice;
  /**
   * The language `best` was chosen for. Present only when the request's
   * `targetLanguage` decided `best`; when absent, `best` is the
   * language-independent pick.
   */
  target_language?: string;
  /** The per-language comparison behind that choice; present with `target_language`. */
  language_evidence_ref?: string;
}

/**
 * Helper to convert typed arrays to regular number array.
 * Useful for JSON serialization or working with libraries that expect number[].
 */
export function toNumberArray(arr: Float32Array | Int32Array): number[] {
  return Array.from(arr);
}

/**
 * Helper to convert number array to Float32Array.
 */
export function toFloat32Array(arr: number[]): Float32Array {
  return new Float32Array(arr);
}
