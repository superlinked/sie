/**
 * @superlinked/sie-sdk - Official TypeScript SDK for SIE (Search Inference Engine)
 *
 * @example
 * ```typescript
 * import { SIEClient } from "@superlinked/sie-sdk";
 *
 * const client = new SIEClient("http://localhost:8080");
 *
 * // Encode text to get embeddings
 * const result = await client.encode("BAAI/bge-m3", { text: "Hello world" });
 * console.log(result.dense); // Float32Array
 *
 * // Batch encode
 * const results = await client.encode("BAAI/bge-m3", [
 *   { text: "First document" },
 *   { text: "Second document" },
 * ]);
 * ```
 */

// Main client
export { SIEClient } from "./client.js";
export type {
  JobsNamespace,
  FilesNamespace,
  BatchesNamespace,
  FileUploadInput,
} from "./client.js";

// Jobs surface (client.jobs) — pure helpers + wire types
export { buildJobBody, TERMINAL_JOB_STATES } from "./jobs.js";
export type {
  JobState,
  JobItem,
  JobSource,
  SubmitJobOptions,
  JobPreflight,
  JobChunk,
  JobSubmitResult,
  JobStatus,
  JobItemErrorDetail,
  JobResultItem,
  JobResults,
} from "./jobs.js";

// Version
export { SDK_VERSION } from "./version.js";

// Types
export type {
  // Core types
  AudioInput,
  EncodeItem,
  ExtractItem,
  Item,
  VideoInput,
  SparseResult,
  TimingInfo,
  EncodeResult,
  ScoreEntry,
  ScoreInputTokensDetails,
  ScoreUsage,
  ScoreResult,
  Entity,
  Relation,
  Classification,
  DetectedObject,
  ExtractItemError,
  ExtractResult,
  // Model and cluster info
  ModelCapabilities,
  ModelDims,
  ModelInfo,
  ModelLoadError,
  ModelRouting,
  ModelState,
  PendingGeneration,
  PendingGenerationGroup,
  ProfileInfo,
  WireModelInfo,
  WorkerInfo,
  CapacityInfo,
  ClusterSummary,
  ClusterWorkerInfo,
  NumericalProcessInventory,
  NumericalProcessObservation,
  NumericalProfileSnapshot,
  NumericalProfileObservation,
  NumericalAdmissionObservation,
  ModelSummary,
  ServerInfo,
  GPUMetrics,
  ModelConfig,
  ModelStatus,
  WorkerStatusMessage,
  ClusterStatusMessage,
  StatusMessage,
  // Pool types
  CreatePoolOptions,
  PoolSpec,
  PoolStatus,
  PoolInfo,
  // Files (client.files) — OpenAI-compatible file objects
  File as SIEFile,
  FileList,
  FileDeleted,
  // Batches (client.batches) — OpenAI-compatible batch objects
  Batch,
  BatchList,
  BatchRequestCounts,
  // Options
  DType,
  OutputDType,
  OutputType,
  SIEClientOptions,
  EncodeOptions,
  ScoreOptions,
  ExtractOptions,
  // Generation
  FinishReason,
  GenerationUsage,
  JsonSchemaGrammar,
  RegexGrammar,
  EbnfGrammar,
  GenerateGrammar,
  GenerateOptions,
  StreamGenerateOptions,
  GenerateResult,
  // Streaming generate (SSE)
  GenerationChunkError,
  GenerateChunk,
  // Chat completions (OpenAI-compatible)
  ChatMessage,
  ToolCall,
  ToolSpec,
  ToolCallDelta,
  ToolChoice,
  ResponseFormat,
  ChatFinishReason,
  ChatCompletionRequest,
  ChatCompletion,
  ChatChoice,
  ChatUsage,
  ChatCompletionChunk,
  ChatChunkChoice,
  ChatDelta,
  // Responses (OpenAI-compatible)
  ResponseInputText,
  ResponseInputImage,
  ResponseInputContent,
  ResponseItemStatus,
  ResponseInputMessage,
  ResponseFunctionCall,
  ResponseCustomToolCall,
  ResponseFunctionCallOutput,
  ResponseCustomToolCallOutput,
  ResponseOutputText,
  ResponseOutputMessage,
  ResponseOutputItem,
  ResponseInputItem,
  ResponseFunctionTool,
  ResponseCustomTool,
  ResponseTool,
  ResponseToolChoice,
  ResponseReasoning,
  ResponseTextFormat,
  ResponseTextConfig,
  ResponseRequest,
  ResponseUsage,
  ResponseResult,
  ResponseLifecycleEvent,
  ResponseOutputItemEvent,
  ResponseContentPartEvent,
  ResponseOutputTextDeltaEvent,
  ResponseOutputTextDoneEvent,
  ResponseFunctionCallArgumentsDeltaEvent,
  ResponseFunctionCallArgumentsDoneEvent,
  ResponseCustomToolCallInputDeltaEvent,
  ResponseCustomToolCallInputDoneEvent,
  ResponseStreamEvent,
  // Cost-estimate dry run (client.estimate)
  AppliedRate,
  RateIdentity,
  CostEstimate,
  UsdPerCredit,
  // Model recommendation (client.recommend)
  RecommendOptions,
  RecommendedChoice,
  Recommendation,
} from "./types.js";

// Utility functions
export { toNumberArray, toFloat32Array } from "./types.js";

// Encoding result helpers (for integrations)
export {
  denseEmbedding,
  sparseEmbedding,
  sparseEmbeddingMap,
  normalizeSparseVector,
  multivectorEmbedding,
  type SparseVector,
} from "./encoding.js";

// Errors
export {
  SIEError,
  SIEConnectionError,
  RequestError,
  ServerError,
  ProvisioningError,
  PoolError,
  LoraLoadingError,
  ModelLoadingError,
  ModelLoadFailedError,
  ResourceExhaustedError,
  SIEStreamError,
  InputTooLongError,
  EstimateUnroutableError,
  IncompleteBatchError,
  JobFailedError,
  MalformedChunkError,
  RateLimitError,
  InsufficientCreditsError,
  SpendLimitError,
  AccountInactiveError,
  RelayUnavailableError,
  AccountStateUnavailableError,
} from "./errors.js";

// Client-side scoring (MaxSim for ColBERT-style models)
export { maxsim, maxsimDocuments, maxsimBatch } from "./scoring.js";
export type {
  ChoiceAnswer,
  ChoiceQuestion,
  DecisionAnswer,
  DecisionBatchRequest,
  DecisionBatchResult,
  DecisionInput,
  DecisionInputResult,
  DecisionOptions,
  DecisionQuestion,
  DecisionRequest,
  DecisionResult,
  NotApplicableAnswer,
  PredicateAnswer,
  PredicateQuestion,
  RefusalAnswer,
  ScoreAnswer,
  ScoreQuestion,
} from "./decisions.js";
export { cascadeDecisions, fitSecondLook } from "./cascade.js";
export type {
  CascadeAnswer,
  CascadeOptions,
  CascadeQuestion,
  CascadeRequest,
  CascadeResult,
  CascadeStage,
  CombinedScore,
  SecondLook,
  SecondLookShares,
} from "./cascade.js";
export { choiceConfidence, scoreConfidence, MAX_SCORE_LEVELS } from "./systemone.js";
export type {
  SystemOneOptions,
  SystemOneResult,
  SystemOneState,
  SystemOneUsage,
} from "./systemone.js";

// Low-level utilities (for advanced users)
export { packMessage, unpackMessage } from "./msgpack.js";
export {
  toImageBytes,
  toImageWireFormat,
  detectImageFormat,
  type ImageInput,
  type ImageWireFormat,
} from "./images.js";
