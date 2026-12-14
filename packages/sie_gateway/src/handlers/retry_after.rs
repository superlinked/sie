//! The gateway's `Retry-After` hints, shared by the handlers that answer
//! a retryable condition.

/// The `Retry-After` hints (seconds, as the wire strings stamped directly onto
/// retryable capacity responses) the gateway returns for each cold-load /
/// provisioning condition. One typed home for what were six loose constants,
/// and the seam a future PR populates from config to make these an operator
/// dial without a rebuild (see #1574). The named `*_RETRY_AFTER` constants
/// in `proxy` and `worker_outcome` are thin aliases over
/// [`RetryAfter::DEFAULT`], so existing call sites are unchanged.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RetryAfter {
    pub provisioning: &'static str,
    pub backpressure: &'static str,
    pub gateway_timeout: &'static str,
    pub model_loading: &'static str,
    pub resource_exhausted: &'static str,
    pub lora_loading: &'static str,
    pub queue_full: &'static str,
}

impl RetryAfter {
    /// Compile-time defaults. `provisioning` is the longer pre-execution
    /// capacity-miss hint (kept within the range common OpenAI SDKs honor);
    /// the rest are short transient-retry hints.
    pub const DEFAULT: RetryAfter = RetryAfter {
        provisioning: "60",
        backpressure: "5",
        gateway_timeout: "5",
        model_loading: "5",
        resource_exhausted: "5",
        lora_loading: "5",
        queue_full: "5",
    };
}
