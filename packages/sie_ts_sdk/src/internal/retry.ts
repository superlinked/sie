/**
 * Retry logic with exponential backoff and jitter
 */

import {
  DEFAULT_MAX_RETRY_DELAY,
  DEFAULT_RETRY_DELAY,
  RESOURCE_EXHAUSTED_DEFAULT_DELAY,
  RESOURCE_EXHAUSTED_MAX_DELAY,
  RETRY_AFTER_MIN_DELAY,
  SHOULD_RETRY_HEADER,
} from "./constants.js";

const RETRY_JITTER_FRACTION = 0.25;

/**
 * Compute backoff with decorrelated jitter
 * @param attempt - The current attempt number (0-indexed)
 * @param baseDelay - Base delay in milliseconds
 * @param maxDelay - Maximum delay in milliseconds
 */
export function computeBackoffWithJitter(
  attempt: number,
  baseDelay: number = DEFAULT_RETRY_DELAY,
  maxDelay: number = DEFAULT_MAX_RETRY_DELAY,
): number {
  const exponentialDelay = baseDelay * 2 ** attempt;
  const cappedDelay = Math.min(exponentialDelay, maxDelay);
  // Decorrelated jitter: random value between 0 and cappedDelay
  return Math.random() * cappedDelay;
}

/**
 * Apply bounded downward jitter to a fixed retry delay.
 *
 * The jittered value is drawn from [delay * 0.75, delay], so it never
 * exceeds the caller's existing timeout cap.
 */
export function applyRetryJitter(delay: number): number {
  if (delay <= 0) return Math.max(delay, 0);
  const low = delay * (1 - RETRY_JITTER_FRACTION);
  return Math.max(0, low + Math.random() * (delay - low));
}

/**
 * Whether the server says that this response must not be retried.
 *
 * `X-Should-Retry: false` wins over the status, the error code and
 * `Retry-After`. Any other value changes nothing. Mirrors the Python SDK's
 * `must_not_be_retried`.
 */
export function mustNotBeRetried(response: Response): boolean {
  return response.headers.get(SHOULD_RETRY_HEADER)?.trim().toLowerCase() === "false";
}

/**
 * The wait (ms) before a retry: the `Retry-After` hint, or `fallback` without
 * one. A hint is honoured as it is, except that one below
 * `RETRY_AFTER_MIN_DELAY` waits that long, with jitter. Mirrors the Python
 * SDK's `retry_after_or_default`.
 */
export function retryAfterOrDefault(retryAfter: number | undefined, fallback: number): number {
  if (retryAfter === undefined) return fallback;
  if (retryAfter < RETRY_AFTER_MIN_DELAY) return applyRetryJitter(RETRY_AFTER_MIN_DELAY);
  return retryAfter;
}

/**
 * Compute the next sleep interval (ms) for a `503 RESOURCE_EXHAUSTED` retry.
 *
 * Mirrors the Python SDK's `compute_oom_backoff`: a first-retry
 * `Retry-After` hint is honoured as `retryAfterOrDefault` describes (capped
 * at `maxDelay`); subsequent retries use bounded exponential backoff,
 * `max(baseDelay, retryAfter) * 2**attempt` capped at `maxDelay`, with
 * bounded downward jitter so a fleet of clients evicted by the same OOM event
 * does not retry in lockstep. Always returns a value in `[0, maxDelay]`.
 *
 * @param retryAfter - Parsed `Retry-After` hint in milliseconds, if any
 * @param attempt - 0-indexed retry number (0 = first retry)
 */
export function computeOomBackoff(
  retryAfter: number | undefined,
  attempt: number,
  baseDelay: number = RESOURCE_EXHAUSTED_DEFAULT_DELAY,
  maxDelay: number = RESOURCE_EXHAUSTED_MAX_DELAY,
): number {
  if (retryAfter !== undefined && attempt === 0) {
    return Math.min(retryAfterOrDefault(retryAfter, baseDelay), maxDelay);
  }
  // `max(...)`: a zero hint falls back to `baseDelay`, and a hint above
  // `baseDelay` keeps the schedule non-decreasing (see the Python SDK's
  // `compute_oom_backoff` for the full rationale).
  const base = retryAfter !== undefined ? Math.max(baseDelay, retryAfter) : baseDelay;
  const capped = Math.max(0, Math.min(base * 2 ** attempt, maxDelay));
  return applyRetryJitter(capped);
}

const RETRY_AFTER_SECONDS = /^\d+(?:\.\d+)?$/;
const RETRY_AFTER_HTTP_DATE = /^[A-Za-z]{3}, \d{2} [A-Za-z]{3} \d{4} \d{2}:\d{2}:\d{2} GMT$/;

/**
 * Parse Retry-After header value
 *
 * Accepts non-negative delay seconds (fractions allowed) and the IMF-fixdate
 * HTTP-date form. A date in the past gives 0. Any other value is
 * unusable. `packages/wire-fixtures/retry_classification.json` pins these
 * cases for both SDKs.
 *
 * @param header - The Retry-After header value
 * @returns Delay in milliseconds, or undefined if absent or invalid
 */
export function getRetryAfter(header: string | null): number | undefined {
  if (!header) return undefined;
  const value = header.trim();

  // `Retry-After: 0` is a valid hint, not replaced by the default delay.
  if (RETRY_AFTER_SECONDS.test(value)) {
    const seconds = Number(value);
    return Number.isFinite(seconds) ? seconds * 1000 : undefined;
  }

  if (RETRY_AFTER_HTTP_DATE.test(value)) {
    const when = Date.parse(value);
    if (!Number.isNaN(when)) {
      return Math.max(when - Date.now(), 0);
    }
  }

  return undefined;
}
