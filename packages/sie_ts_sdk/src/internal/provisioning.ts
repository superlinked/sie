/**
 * Shared provisioning / retry loop for non-streaming POST endpoints.
 *
 * Both {@link SIEClient.generate} and {@link SIEClient.chatCompletions}
 * receive the same pre-execution capacity signals from the gateway —
 * `503` with a known error code (`PROVISIONING`, `MODEL_LOADING` or
 * `RESOURCE_EXHAUSTED`) — and retry them under a `provisionTimeout`
 * budget when the caller's `waitForCapacity` flag is set. A `504` is
 * post-publish, and a rejected `performFetch` may fire after the body was
 * sent, so both are terminal here — this loop serves non-idempotent
 * generation and a retry could double-bill.
 *
 * This helper centralises that loop. Callers supply a `performFetch`
 * callback that issues a fresh `fetch` per attempt (the request must be
 * re-buildable, which the JSON chat path satisfies trivially since the
 * body is a plain object). The loop returns the first successful
 * response or throws a typed error.
 *
 * The streaming path has its own loop, because it needs abortable sleeps
 * composed with the caller's `AbortSignal` (see `consumeSseStream` in
 * `client.ts`). Both take their delays from {@link generationRetryDelay}.
 */

import {
  ModelLoadingError,
  ProvisioningError,
  RateLimitError,
  RequestError,
  ResourceExhaustedError,
  ServerError,
} from "../errors.js";
import type { RequestMetadata } from "../types.js";
import {
  BACKPRESSURE_503_DEFAULT_DELAY,
  BACKPRESSURE_503_ERROR_CODES,
  DEFAULT_RETRY_DELAY,
  HTTP_GATEWAY_TIMEOUT,
  HTTP_TOO_MANY_REQUESTS,
  MODEL_LOADING_DEFAULT_DELAY,
  MODEL_LOADING_ERROR_CODE,
  PROVISIONING_ERROR_CODE,
  RATE_LIMIT_DEFAULT_DELAY,
  RESOURCE_EXHAUSTED_ERROR_CODE,
  RESOURCE_EXHAUSTED_MAX_RETRIES,
  RETRY_AFTER_GATED_503_ERROR_CODES,
  SUBMIT_RETRY_503_ERROR_CODES,
} from "./constants.js";
import {
  getErrorCode,
  getErrorParam,
  getRetryAfter,
  handleError,
  parseRequestMetadata,
  readRequestId,
  throwIfModelLoadFailed,
} from "./parsing.js";
import {
  applyRetryJitter,
  computeOomBackoff,
  mustNotBeRetried,
  retryAfterOrDefault,
} from "./retry.js";

/** Options controlling the provisioning retry loop. */
export interface ProvisioningOptions {
  /** Model name (used to populate `ModelLoadingError.model`). */
  model: string;
  /** GPU label passed through to `ProvisioningError`. May be `undefined`. */
  gpu: string | undefined;
  /**
   * Whether to wait for capacity. When `true`, `503 PROVISIONING`,
   * `503 MODEL_LOADING` and `503 RESOURCE_EXHAUSTED` are retried until
   * `provisionTimeoutMs` is exhausted (`RESOURCE_EXHAUSTED` additionally
   * bounded by `RESOURCE_EXHAUSTED_MAX_RETRIES`); when `false`, the first one
   * throws its typed error, matching the Python SDK. It does NOT gate the
   * admission rejections of {@link admissionRetryDelay}. A `504` gateway
   * timeout and any rejected `performFetch` are ALWAYS terminal here: this
   * loop serves non-idempotent generation, so a retry could double-bill.
   */
  waitForCapacity: boolean;
  /**
   * Total cumulative wall-clock budget (ms) for retries. Defaults to
   * `DEFAULT_PROVISION_TIMEOUT` if omitted.
   */
  provisionTimeoutMs: number;
}

/** Sleep for `ms` milliseconds. Non-abortable; the non-streaming surface
 * does not expose an AbortSignal to the caller. */
function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Budget check + backoff for one `503 RESOURCE_EXHAUSTED` retry.
 *
 * Mirrors the Python SDK's `next_oom_retry_delay`: throws
 * {@link ResourceExhaustedError} when the caller does not wait for capacity,
 * the retry budget is exhausted (`oomRetries >= maxOomRetries`) or the
 * provision budget has elapsed. Otherwise returns the delay (ms) to sleep
 * before the next attempt. A backoff longer than the remaining budget is
 * shortened to it, so one last attempt is made when the budget ends.
 *
 * Distinct from MODEL_LOADING: the model is already resident, the
 * request just lost the race for compute resources. This is a SAFE
 * pre-execution signal: the worker rejected the request before running it.
 *
 * @internal
 */
export function nextOomRetryDelay(opts: {
  waitForCapacity: boolean;
  retryAfter: number | undefined;
  oomRetries: number;
  maxOomRetries: number;
  elapsedMs: number;
  provisionTimeoutMs: number;
  model: string;
  param?: string | null;
  request?: RequestMetadata;
}): number {
  const {
    waitForCapacity,
    retryAfter,
    oomRetries,
    maxOomRetries,
    elapsedMs,
    provisionTimeoutMs,
    model,
    param,
    request,
  } = opts;
  if (!waitForCapacity || oomRetries >= maxOomRetries || elapsedMs >= provisionTimeoutMs) {
    throw new ResourceExhaustedError(
      `Server resource exhausted after ${oomRetries} retry attempt(s) for model '${model}'`,
      { model, retries: oomRetries, param, request, retryAfter },
    );
  }
  return Math.min(computeOomBackoff(retryAfter, oomRetries), provisionTimeoutMs - elapsedMs);
}

/**
 * Delay (ms) before retrying a `503 MODEL_LOADING`. Throws
 * {@link ModelLoadingError} when the caller does not wait for capacity or the
 * provision budget has elapsed.
 *
 * @internal
 */
export async function modelLoadingRetryDelay(
  response: Response,
  opts: {
    waitForCapacity: boolean;
    elapsedMs: number;
    provisionTimeoutMs: number;
    model: string;
  },
): Promise<number> {
  const { waitForCapacity, elapsedMs, provisionTimeoutMs, model } = opts;
  const retryAfter = getRetryAfter(response);
  if (!waitForCapacity || elapsedMs >= provisionTimeoutMs) {
    throw new ModelLoadingError(
      waitForCapacity
        ? `Model loading timeout after ${(elapsedMs / 1000).toFixed(1)}s for '${model}'`
        : `Model '${model}' is loading; not waiting because waitForCapacity is false`,
      model,
      await getErrorParam(response.clone()),
      parseRequestMetadata(response.headers),
      retryAfter,
    );
  }
  return Math.min(
    retryAfterOrDefault(retryAfter, MODEL_LOADING_DEFAULT_DELAY),
    provisionTimeoutMs - elapsedMs,
  );
}

/**
 * Delay (ms) before retrying a pre-execution admission rejection, or
 * `undefined` when the response is not a retryable admission signal (the
 * caller then falls through to its existing terminal handling).
 *
 * Handles the pass-2 audit backpressure/billing signals that are safe to retry
 * because NO work has been published to the queue yet — they are admission
 * decisions the gateway/self-hosted server makes *before* dispatch, so
 * retrying is idempotent even on the non-idempotent generate paths:
 *
 * - `429 TOO_MANY_REQUESTS` (code `RATE_LIMIT`, B1) — per-key/per-account rate
 *   limiting. On give-up (provision-timeout budget spent) throws a typed
 *   {@link RateLimitError} carrying the last `Retry-After`.
 * - `503 BILLING_CAPACITY_UNAVAILABLE` (B2 — a gateway-local billing-family
 *   cap, NOT customer credit exhaustion) and `503 QUEUE_FULL` (B7 — self-hosted
 *   queue backpressure, #3180). On give-up throws the server's terminal 503
 *   verbatim via {@link handleError} (a {@link ServerError} preserving the code).
 * - `503 QUEUE_UNAVAILABLE` / `transport_failure` carrying a usable
 *   `Retry-After`: the gateway rejected the publish under queue backpressure.
 *   Without the hint these codes stay terminal. The give-up matches the
 *   previous arm.
 * - `503 KEY_STATE_UNAVAILABLE` carrying a usable `Retry-After`: SIE Cloud has
 *   not yet decided whether the API key is valid, for example on the first
 *   request with a key created moments ago. Without the hint it stays
 *   terminal. The give-up matches the previous arm.
 *
 * `packages/wire-fixtures/retry_classification.json` pins these decisions for
 * both SDKs.
 *
 * Retry timing mirrors the PROVISIONING arm: the server-supplied `Retry-After`
 * is honored as `retryAfterOrDefault` describes, and the SDK's own fallback
 * default is jittered.
 * Give-up: when the budget is spent OR the next wait would consume the rest of
 * it (leaving no room for the retried request to run), the typed root cause is
 * surfaced NOW instead of sleeping the budget away and letting the outer loop
 * mask it.
 *
 * IMPORTANT: 402/403 credit/account failures are deliberately NOT handled here.
 * They are terminal and must never be retried; {@link handleError} maps them to
 * typed exceptions on the first response. Mirrors the Python SDK's
 * `admission_retry_delay`.
 *
 * @internal
 */
export async function admissionRetryDelay(
  response: Response,
  opts: { startTime: number; provisionTimeoutMs: number },
): Promise<number | undefined> {
  const { startTime, provisionTimeoutMs } = opts;
  const { status } = response;

  if (status === HTTP_TOO_MANY_REQUESTS) {
    const retryAfter = getRetryAfter(response);
    const elapsed = Date.now() - startTime;
    const remaining = provisionTimeoutMs - elapsed;
    const delay = retryAfterOrDefault(
      retryAfter,
      applyRetryJitter(Math.min(RATE_LIMIT_DEFAULT_DELAY, remaining)),
    );
    if (remaining <= 0 || delay >= remaining) {
      // Preserve the gateway request id from the final 429 so the typed
      // give-up stays correlatable with gateway logs, matching the direct
      // terminal 429 mapped by `handleError` (#3136).
      throw new RateLimitError(
        `Rate limited (429); retry budget (${provisionTimeoutMs}ms) exhausted after ${elapsed}ms`,
        {
          retryAfter,
          requestId: readRequestId(response),
          param: await getErrorParam(response.clone()),
          request: parseRequestMetadata(response.headers),
        },
      );
    }
    return delay;
  }

  if (status === 503) {
    const code = await getErrorCode(response.clone());
    const retryAfter = getRetryAfter(response);
    const backpressure =
      code !== undefined &&
      (BACKPRESSURE_503_ERROR_CODES.has(code) ||
        (RETRY_AFTER_GATED_503_ERROR_CODES.has(code) && retryAfter !== undefined));
    if (backpressure) {
      const elapsed = Date.now() - startTime;
      const remaining = provisionTimeoutMs - elapsed;
      const delay = retryAfterOrDefault(
        retryAfter,
        applyRetryJitter(Math.min(BACKPRESSURE_503_DEFAULT_DELAY, remaining)),
      );
      if (remaining <= 0 || delay >= remaining) {
        // Budget spent (or the next wait would consume it): surface the
        // server's terminal 503 (ServerError, code preserved). `handleError`
        // always throws.
        await handleError(response);
      }
      return delay;
    }
  }

  return undefined;
}

/**
 * Delay (ms) before sending a refused job or batch submit again, or
 * `undefined`.
 *
 * A submit is not idempotent. Only a 503 with a code in
 * {@link SUBMIT_RETRY_503_ERROR_CODES} and a usable `Retry-After` is retried,
 * because the gateway sends that before it accepts anything, and only if the
 * server does not forbid it (`mustNotBeRetried`). The wait and the
 * give-up are those of {@link admissionRetryDelay}: once the next wait does not
 * fit in the budget, the response is thrown as it is. Mirrors the Python SDK's
 * `submit_retry_delay`.
 *
 * @internal
 */
export async function submitRetryDelay(
  response: Response,
  opts: { startTime: number; provisionTimeoutMs: number },
): Promise<number | undefined> {
  if (response.status !== 503 || getRetryAfter(response) === undefined) return undefined;
  if (mustNotBeRetried(response)) return undefined;
  const code = await getErrorCode(response.clone());
  if (code === undefined || !SUBMIT_RETRY_503_ERROR_CODES.has(code)) return undefined;
  return admissionRetryDelay(response, opts);
}

/** The retries one generation call has made so far. */
export interface GenerationRetryState {
  startTime: number;
  oomRetries: number;
}

/**
 * Delay (ms) before sending a refused generation request again.
 *
 * Only explicit pre-execution signals are retried: `503 PROVISIONING`,
 * `503 MODEL_LOADING`, `503 RESOURCE_EXHAUSTED` and the admission rejections
 * of {@link admissionRetryDelay}. Any other answer, and one that the server
 * says not to retry, throws its typed error.
 * Shared by the buffered calls and the streams, so a refusal is treated the
 * same whether it is an HTTP status or the first event of a stream. Mirrors
 * the Python SDK's `next_stream_retry_delay`.
 *
 * @internal
 */
export async function generationRetryDelay(
  response: Response,
  opts: ProvisioningOptions,
  state: GenerationRetryState,
): Promise<number> {
  const { model, gpu, waitForCapacity, provisionTimeoutMs } = opts;

  // 502 MODEL_LOAD_FAILED is terminal — surface immediately.
  await throwIfModelLoadFailed(response, model);
  if (mustNotBeRetried(response)) await throwFinalRefusal(response, opts, state.oomRetries);

  if (response.status === 503) {
    const errorCode = await getErrorCode(response.clone());
    const elapsed = Date.now() - state.startTime;
    if (errorCode === PROVISIONING_ERROR_CODE) {
      const retryAfter = getRetryAfter(response);
      if (!waitForCapacity || elapsed >= provisionTimeoutMs) {
        throw new ProvisioningError(
          waitForCapacity
            ? `Provisioning timeout after ${elapsed}ms`
            : "No capacity available. Server is provisioning.",
          gpu,
          retryAfter,
          await getErrorParam(response.clone()),
          parseRequestMetadata(response.headers),
        );
      }
      return Math.min(
        retryAfterOrDefault(retryAfter, applyRetryJitter(DEFAULT_RETRY_DELAY)),
        provisionTimeoutMs - elapsed,
      );
    }
    if (errorCode === MODEL_LOADING_ERROR_CODE) {
      return modelLoadingRetryDelay(response, {
        waitForCapacity,
        elapsedMs: elapsed,
        provisionTimeoutMs,
        model,
      });
    }
    if (errorCode === RESOURCE_EXHAUSTED_ERROR_CODE) {
      const delay = nextOomRetryDelay({
        waitForCapacity,
        retryAfter: getRetryAfter(response),
        oomRetries: state.oomRetries,
        maxOomRetries: RESOURCE_EXHAUSTED_MAX_RETRIES,
        elapsedMs: elapsed,
        provisionTimeoutMs,
        model,
        param: await getErrorParam(response.clone()),
        request: parseRequestMetadata(response.headers),
      });
      state.oomRetries += 1;
      return delay;
    }
  }

  // Retryable pre-execution admission backpressure (pass-2 audit B1/B2/B7):
  // a 429 RATE_LIMIT, or a retryable 503 (BILLING_CAPACITY_UNAVAILABLE /
  // QUEUE_FULL). These are admission rejections BEFORE the work is published,
  // so retrying is safe (unlike the post-publish 504 below). Honor
  // Retry-After within the provision-timeout budget; a give-up throws a typed
  // RateLimitError (429) or the server's terminal 503. 402/403 credit/account
  // errors are terminal and NOT handled here.
  const admissionDelay = await admissionRetryDelay(response, {
    startTime: state.startTime,
    provisionTimeoutMs,
  });
  if (admissionDelay !== undefined) return admissionDelay;

  // Do NOT retry 504. A 504 GATEWAY_TIMEOUT is a *post-publish* timeout:
  // the work item is already on the queue and a worker may be — or have
  // finished — generating. Generation is non-idempotent and carries no
  // dedup key, so retrying could issue a SECOND billable generation.
  // The pre-execution 503 signals above remain retryable because those
  // fire before any generation can have started (Python SDK parity).
  if (response.status === HTTP_GATEWAY_TIMEOUT) {
    throw new ServerError(
      "Gateway timed out (504) after the request was published to the queue; " +
        "a worker may already be generating. Not retried because generation is " +
        "non-idempotent (retrying could double-bill). Re-issue manually if needed.",
      await getErrorCode(response.clone()),
      HTTP_GATEWAY_TIMEOUT,
      readRequestId(response),
      await getErrorParam(response.clone()),
      parseRequestMetadata(response.headers),
      getRetryAfter(response),
    );
  }

  if (!response.ok) {
    await handleError(response);
  }
  throw new RequestError(`Unexpected response status ${response.status}`);
}

/**
 * Throw a capacity or admission refusal that answers a request the server
 * already accepted.
 *
 * Such an answer came back through a Modal continuation. The POST may have run,
 * so it is never sent again, even for a `503 PROVISIONING` or a `429` with
 * `Retry-After`. Mirrors the Python SDK's `raise_for_accepted_response`.
 */
async function throwIfAcceptedRefused(
  response: Response,
  opts: ProvisioningOptions,
  retries: number,
): Promise<void> {
  const when = " when the accepted request answered; it is not sent again";
  await throwFinalRefusal(response, opts, retries, when);
}

/**
 * Throw the typed error of a capacity or admission refusal that is not
 * retried. `why` ends the message of a capacity error. Any other response
 * returns.
 *
 * @internal
 */
export async function throwFinalRefusal(
  response: Response,
  { model, gpu }: Pick<ProvisioningOptions, "model" | "gpu">,
  retries: number,
  why = "; the server says not to retry",
): Promise<void> {
  if (response.status !== 503 && response.status !== HTTP_TOO_MANY_REQUESTS) return;
  const errorCode = response.status === 503 ? await getErrorCode(response.clone()) : undefined;
  const retryAfter = getRetryAfter(response);
  const param = await getErrorParam(response.clone());
  const request = parseRequestMetadata(response.headers);
  if (errorCode === PROVISIONING_ERROR_CODE) {
    throw new ProvisioningError(`No capacity${why}`, gpu, retryAfter, param, request);
  }
  if (errorCode === MODEL_LOADING_ERROR_CODE) {
    throw new ModelLoadingError(
      `Model '${model}' was still loading${why}`,
      model,
      param,
      request,
      retryAfter,
    );
  }
  if (errorCode === RESOURCE_EXHAUSTED_ERROR_CODE) {
    throw new ResourceExhaustedError(`Server resource exhausted for model '${model}'${why}`, {
      model,
      retries,
      param,
      request,
      retryAfter,
    });
  }
  await handleError(response);
}

/**
 * Wrap a non-streaming POST attempt in the shared provisioning retry loop.
 *
 * The `performFetch` callback MUST re-issue the request from scratch on
 * each invocation — never reuse a consumed `Response`. It is responsible
 * for its own per-attempt timeout and for translating low-level
 * `TypeError` / `AbortError` into `SIEConnectionError`. It gets the start of
 * the retry budget, and says whether the answer came through a continuation
 * of a request the server had already accepted.
 *
 * The loop returns the first non-retryable success (`status === 200`).
 * Any other terminal status throws (see {@link generationRetryDelay}).
 *
 * @internal
 */
export async function withProvisioningRetry(
  performFetch: (startTime: number) => Promise<{ response: Response; accepted: boolean }>,
  opts: ProvisioningOptions,
): Promise<Response> {
  const state: GenerationRetryState = { startTime: Date.now(), oomRetries: 0 };

  while (true) {
    const { response, accepted } = await performFetch(state.startTime);
    if (response.status === 200) return response;
    if (accepted) await throwIfAcceptedRefused(response, opts, state.oomRetries);
    await sleep(await generationRetryDelay(response, opts, state));
  }
}
