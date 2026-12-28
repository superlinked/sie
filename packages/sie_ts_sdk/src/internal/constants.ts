/**
 * Internal constants for the SIE TypeScript SDK
 */

export const MSGPACK_CONTENT_TYPE = "application/msgpack";
export const JSON_CONTENT_TYPE = "application/json";

export const HTTP_CLIENT_ERROR_MIN = 400;
export const HTTP_CLIENT_ERROR_MAX = 499;
export const HTTP_GATEWAY_TIMEOUT = 504;
export const SHOULD_RETRY_HEADER = "X-Should-Retry";

// Default timeouts and delays. The per-attempt timeout must outlast the
// gateway's default 120 s request deadline, so its typed 504 reaches the caller
// before the client gives up on a request the server is still running, and the
// 303 that a server on Modal sends a little after 150 s (matches the Python
// SDK's DEFAULT_READ_TIMEOUT_S).
export const DEFAULT_TIMEOUT = 180_000; // 180 seconds
// Floor for long-running POSTs (jobs.submit / files.upload / batches.create) so
// a large upload / job preflight / batch creation does not abort while the
// server keeps working. Matches the Python SDK's 120s floor.
export const DEFAULT_LONG_RUNNING_TIMEOUT = 120_000; // 2 minutes
export const DEFAULT_PROVISION_TIMEOUT = 900_000; // 15 minutes (900s matches the Python SDK's DEFAULT_PROVISION_TIMEOUT_S)
export const DEFAULT_RETRY_DELAY = 5_000; // 5 seconds (matches Python SDK)
export const DEFAULT_MAX_RETRY_DELAY = 30_000; // 30 seconds
// The shortest wait for a Retry-After hint. A server that keeps answering
// "Retry-After: 0", or a date in the past, would otherwise get thousands of
// requests a second from one client for the whole retry budget.
export const RETRY_AFTER_MIN_DELAY = 100;
export const DEFAULT_LEASE_RENEWAL_INTERVAL = 60_000; // 1 minute

// jobs.wait() polling — mirrors the Python SDK's jobs.wait defaults.
export const DEFAULT_JOB_WAIT_TIMEOUT = 600_000; // 10 minutes
export const DEFAULT_JOB_WAIT_POLL = 2_000; // 2 seconds

// LoRA loading retry settings
export const LORA_LOADING_MAX_RETRIES = 60; // About a minute of 1 s Retry-After hints for a LoRA load
export const LORA_LOADING_DEFAULT_DELAY = 1_000; // 1 second default retry delay
export const LORA_LOADING_ERROR_CODE = "LORA_LOADING"; // Error code from server

// Model loading retry settings
export const MODEL_LOADING_MAX_RETRIES = 60; // Max retries (60 * 5s = 5 min)
export const MODEL_LOADING_DEFAULT_DELAY = 5_000; // 5 seconds default retry delay
export const MODEL_LOADING_ERROR_CODE = "MODEL_LOADING"; // Error code from server
export const PROVISIONING_ERROR_CODE = "PROVISIONING"; // Error code from gateway provisioning

// RESOURCE_EXHAUSTED (server-side OOM) retry settings — mirror the Python SDK
// (packages/sie_sdk/src/sie_sdk/client/_shared.py).
export const RESOURCE_EXHAUSTED_MAX_RETRIES = 3; // Max bounded retries
export const RESOURCE_EXHAUSTED_DEFAULT_DELAY = 5_000; // Base backoff (ms)
export const RESOURCE_EXHAUSTED_MAX_DELAY = 30_000; // Backoff ceiling (ms)
export const RESOURCE_EXHAUSTED_ERROR_CODE = "RESOURCE_EXHAUSTED"; // Error code from server

// Pre-execution admission backpressure / billing signals (pass-2 audit).
// Emitted BEFORE any work is published to the queue, so retrying is idempotent
// even on the non-idempotent generate paths. Retried on the admission ladder
// (`admissionRetryDelay`), bounded by the provision-timeout budget and the
// server's `Retry-After`. Mirrors the Python SDK
// (packages/sie_sdk/src/sie_sdk/client/_shared.py).
//
// B1 — 429 rate limit (rate_limit.rs): per-key/per-account, default-on.
export const HTTP_TOO_MANY_REQUESTS = 429;
export const RATE_LIMIT_ERROR_CODE = "RATE_LIMIT";
export const RATE_LIMIT_DEFAULT_DELAY = 1_000; // Fallback (ms) when the server omits Retry-After
// B2 — 503 BILLING_CAPACITY_UNAVAILABLE (slab_ledger.rs): a gateway-local
// billing-family cap, NOT customer credit exhaustion. B7 — 503 QUEUE_FULL
// (self-hosted server, #3180): transient queue backpressure. Both send
// Retry-After: 1 and were previously unmatched by the retry ladder.
export const BILLING_CAPACITY_UNAVAILABLE_ERROR_CODE = "BILLING_CAPACITY_UNAVAILABLE";
export const QUEUE_FULL_ERROR_CODE = "QUEUE_FULL";
export const BACKPRESSURE_503_ERROR_CODES: ReadonlySet<string> = new Set([
  BILLING_CAPACITY_UNAVAILABLE_ERROR_CODE,
  QUEUE_FULL_ERROR_CODE,
]);
export const BACKPRESSURE_503_DEFAULT_DELAY = 1_000; // Fallback (ms) when the server omits Retry-After
// The gateway answers a publish rejected by queue backpressure with 503
// QUEUE_UNAVAILABLE (`transport_failure` in the OpenAI envelope used by the
// generation routes) plus Retry-After. The same codes without Retry-After
// report failures that may follow publication, so only the hinted form is
// retryable.
export const QUEUE_UNAVAILABLE_ERROR_CODE = "QUEUE_UNAVAILABLE";
export const OPENAI_TRANSPORT_FAILURE_ERROR_CODE = "transport_failure";
// SIE Cloud answers 503 KEY_STATE_UNAVAILABLE plus Retry-After when it has not
// yet decided whether the API key is valid, for example on the first request
// with a key created moments ago. That decision precedes admission.
export const KEY_STATE_UNAVAILABLE_ERROR_CODE = "KEY_STATE_UNAVAILABLE";
export const RETRY_AFTER_GATED_503_ERROR_CODES: ReadonlySet<string> = new Set([
  QUEUE_UNAVAILABLE_ERROR_CODE,
  OPENAI_TRANSPORT_FAILURE_ERROR_CODE,
  KEY_STATE_UNAVAILABLE_ERROR_CODE,
]);
// `jobs.submit` and `batches.create` start new work on every accepted POST, so
// they retry fewer codes than the inference calls: only those that, with a
// `Retry-After`, refuse the request before it is accepted. `QUEUE_FULL` can
// also report a worker's answer to work already queued, `transport_failure`
// also stands in for codes without an OpenAI equivalent, and
// `BILLING_CAPACITY_UNAVAILABLE` does not by itself say that no job was created,
// so a submit throws all three.
export const SUBMIT_RETRY_503_ERROR_CODES: ReadonlySet<string> = new Set([
  QUEUE_UNAVAILABLE_ERROR_CODE,
  KEY_STATE_UNAVAILABLE_ERROR_CODE,
]);

// Terminal credit / account errors (pass-2 audit B3) — NEVER retried. 402/403
// credit/account failures are mapped to typed exceptions in `handleError` and,
// having no arm on any retry ladder, surface on the first response.
export const HTTP_PAYMENT_REQUIRED = 402;
export const HTTP_FORBIDDEN = 403;
export const INSUFFICIENT_CREDITS_ERROR_CODE = "INSUFFICIENT_CREDITS";
export const KEY_SPEND_LIMIT_EXCEEDED_ERROR_CODE = "KEY_SPEND_LIMIT_EXCEEDED";
export const ACCOUNT_SUSPENDED_ERROR_CODE = "ACCOUNT_SUSPENDED";
export const ACCOUNT_PENDING_REVIEW_ERROR_CODE = "ACCOUNT_PENDING_REVIEW";
export const ACCOUNT_STATE_UNAVAILABLE_ERROR_CODE = "ACCOUNT_STATE_UNAVAILABLE";
// SIE Cloud refuses a request it would serve through SIE Relay, its partner
// capacity, with one of these 403 codes. Terminal like the account errors above.
export const THIRD_PARTY_SERVING_DISABLED_ERROR_CODE = "THIRD_PARTY_SERVING_DISABLED";
export const THIRD_PARTY_RUNTIME_UNLISTED_ERROR_CODE = "THIRD_PARTY_RUNTIME_UNLISTED";
export const THIRD_PARTY_REGION_UNAVAILABLE_ERROR_CODE = "THIRD_PARTY_REGION_UNAVAILABLE";
export const RELAY_UNAVAILABLE_ERROR_CODES: ReadonlySet<string> = new Set([
  THIRD_PARTY_SERVING_DISABLED_ERROR_CODE,
  THIRD_PARTY_RUNTIME_UNLISTED_ERROR_CODE,
  THIRD_PARTY_REGION_UNAVAILABLE_ERROR_CODE,
]);

// Version negotiation headers
export const SDK_VERSION_HEADER = "X-SIE-SDK-Version";
export const SERVER_VERSION_HEADER = "X-SIE-Server-Version";
