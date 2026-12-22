//! [`BatchConfig`] — the shared-mutable caps the batcher consults on
//! every flush decision. Ported from `sie_server/core/batcher.py`.
//!
//! The Python implementation holds this as a plain mutable object and
//! relies on the GIL to serialise reads and writes from the controller
//! vs the batcher loop. In the Rust port we keep the shape identical
//! but hand the `AdaptiveBatchController` an `arc_swap::ArcSwap`
//! snapshot so a flush decision always sees a consistent set of knobs
//! even mid-update — see [`crate::scheduler::BatchFormer`] and
//! [`crate::scheduler::AdaptiveBatchController`] for the wiring.
//!
//! `ArcSwap` isn't pulled in as a dep for this first landing; the
//! controller → batcher channel is a simple `ArcSwap`-equivalent in
//! the follow-up wiring. For now the `BatchFormer` takes a
//! `BatchConfig` by value (with per-former update via
//! `update_config`), which matches Python's "mutate the field in
//! place" semantics closely enough for the primitive tests.
//!
//! Most default values match the Python defaults line-for-line; the
//! two intentional divergences (`coalesce_ms` and `max_batch_requests`)
//! are documented on [`BatchConfig::default`] and locked by the
//! `defaults_diverge_from_python_intentionally` test below.

use std::sync::Arc;

/// Reads one environment variable. Production schedulers read the process
/// environment ([`process_env`]); tests pass a fixed table so they never
/// mutate the environment other tests read.
pub type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// [`EnvLookup`] over the process environment.
#[must_use]
pub fn process_env() -> EnvLookup {
    Arc::new(|var| std::env::var(var).ok())
}

/// Batch formation caps.
///
/// Ported from `sie_server.core.batcher.BatchConfig`.
///
/// Cost semantics are modality-agnostic:
/// * Text: `cost = token count`
/// * Images: `cost = 1` per image
/// * Mixed: component sum
///
/// Defaults intentionally mirror Python's defaults for parity testing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchConfig {
    /// Maximum total cost across all items in a batch before a flush.
    pub max_batch_cost: u64,

    /// Maximum number of items in a batch before a flush.
    pub max_batch_requests: usize,

    /// Maximum wall-clock wait since the *first* pending item arrived
    /// before a timeout flush.
    pub max_batch_wait_ms: f64,

    /// Coalesce window ceiling. See [`BatchConfig::effective_coalesce_ms`]
    /// for the effective value at runtime.
    ///
    /// Intent: set this to the upstream IPC inter-arrival jitter so
    /// a burst of 64 requests lands in a single GPU forward rather
    /// than being split across 2–3 under-filled ones.
    pub coalesce_ms: f64,

    /// Coalesce window as a fraction of [`Self::max_batch_wait_ms`].
    ///
    /// The effective window is
    /// `min(coalesce_ms, max_batch_wait_ms * coalesce_ratio)` — this
    /// keeps the coalesce time proportional when the adaptive
    /// controller mutates `max_batch_wait_ms`.
    pub coalesce_ratio: f64,

    /// Largest request that leaves in one batch even past
    /// [`Self::max_batch_requests`]. `0`, the default, is off: the item
    /// cap cuts a request as it cuts a burst.
    ///
    /// When set, a request of up to this many items whose turn has come is
    /// taken whole (the cost cap and the per-item hard caps still cut). It
    /// is off by default because whether one large batch beats several
    /// smaller ones is the adapter's property: an adapter that pads a
    /// batch to its longest row can be slower on the whole request. It does
    /// not apply inside the runs-alone lane's batchable turns or while a
    /// runs-alone item is pending (see `batch_former`'s module docs).
    pub max_request_items: usize,

    /// Most distinct LoRA selections (see
    /// [`crate::scheduler::LoraSelection`]) one batch takes, the base model
    /// counting as one. `0`, the default, is no limit: a queue that holds
    /// one LoRA's items needs none. The scheduler sets it for a model whose
    /// backend selects LoRA per request, whose queue then mixes LoRAs, to
    /// the engine's own per-batch limit (SGLang's `--max-loras-per-batch`).
    pub max_batch_loras: usize,
}

impl BatchConfig {
    /// Construct with Python-parity defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct with Python-parity defaults, optionally overridden
    /// by env vars. Used by the scheduler registry on startup.
    ///
    /// | Var                                 | Field                | Default | Notes |
    /// |-------------------------------------|----------------------|---------|-------|
    /// | `SIE_BATCHER_MAX_BATCH_WAIT_MS`     | `max_batch_wait_ms`  | 15.0    | Static flush-trigger ceiling — `AdaptiveBatchController` overwrites this on every step but the initial value matters during cold-start (see Python `core/batcher.py:BatchConfig`). |
    /// | `SIE_BATCHER_MAX_BATCH_COST`        | `max_batch_cost`     | 16384   | Static cost cap initial value. When set, it pins every model's cap and adaptive cost range; unset, each model uses its profile's `max_batch_tokens` (see [`crate::scheduler::SchedulerRegistry`]), else 16384. |
    /// | `SIE_BATCHER_MAX_BATCH_REQUESTS`    | `max_batch_requests` | **32**  | Hard count cap (controller does not move). **Diverges from Python's 64** — see [`BatchConfig::default`] for the runtime rationale. |
    /// | `SIE_BATCHER_COALESCE_MS`           | `coalesce_ms`        | **5.0** | Coalesce window ceiling. **Diverges from Python's 15.0** — see [`BatchConfig::default`] for the runtime rationale. |
    /// | `SIE_BATCHER_COALESCE_RATIO`        | `coalesce_ratio`     | 0.5     | Coalesce as fraction of `max_batch_wait_ms`. |
    /// | `SIE_BATCHER_MAX_REQUEST_ITEMS`     | `max_request_items`  | 0 (off) | Largest request kept in one batch past the item cap. Not in Python. |
    ///
    /// Bad values (non-numeric, NaN) log a warning and fall back to
    /// the default — never crash the registry init.
    #[must_use]
    pub fn from_env_or_default() -> Self {
        Self::from_lookup(&|var| std::env::var(var).ok())
    }

    /// [`Self::from_env_or_default`] reading variables through `lookup`.
    #[must_use]
    pub fn from_lookup(lookup: &dyn Fn(&str) -> Option<String>) -> Self {
        let mut c = Self::default();

        let get_f64 = |var: &str| -> Option<f64> {
            lookup(var).and_then(|s| {
                s.parse::<f64>().ok().filter(|v| v.is_finite()).or_else(|| {
                    tracing::warn!(
                        var = var,
                        raw = s.as_str(),
                        "batcher env var: ignoring non-numeric/non-finite value"
                    );
                    None
                })
            })
        };
        let get_usize = |var: &str| -> Option<usize> { lookup(var).and_then(|s| s.parse().ok()) };

        if let Some(v) = get_f64("SIE_BATCHER_MAX_BATCH_WAIT_MS") {
            c.max_batch_wait_ms = v;
        }
        if let Some(v) = Self::max_batch_cost_override(lookup) {
            c.max_batch_cost = v;
        }
        if let Some(v) = get_usize("SIE_BATCHER_MAX_BATCH_REQUESTS") {
            c.max_batch_requests = v;
        }
        if let Some(v) = get_f64("SIE_BATCHER_COALESCE_MS") {
            c.coalesce_ms = v;
        }
        if let Some(v) = get_f64("SIE_BATCHER_COALESCE_RATIO") {
            c.coalesce_ratio = v;
        }
        if let Some(v) = get_usize("SIE_BATCHER_MAX_REQUEST_ITEMS") {
            c.max_request_items = v;
        }

        tracing::info!(
            max_batch_cost = c.max_batch_cost,
            max_batch_requests = c.max_batch_requests,
            max_batch_wait_ms = c.max_batch_wait_ms,
            coalesce_ms = c.coalesce_ms,
            coalesce_ratio = c.coalesce_ratio,
            max_request_items = c.max_request_items,
            "batcher: BatchConfig constructed from env+defaults"
        );

        c
    }

    /// The operator's static cost cap, `SIE_BATCHER_MAX_BATCH_COST`, when
    /// `lookup` finds it set to an unsigned integer.
    ///
    /// When present it wins over each model's own `max_batch_tokens`: the
    /// scheduler registry is then built cost-pinned and every model keeps
    /// this cap and the adaptive range derived from it, as before per-model
    /// budgets existed. Unparseable values are ignored, as in
    /// [`Self::from_env_or_default`].
    #[must_use]
    pub fn max_batch_cost_override(lookup: &dyn Fn(&str) -> Option<String>) -> Option<u64> {
        parse_max_batch_cost(lookup("SIE_BATCHER_MAX_BATCH_COST").as_deref())
    }

    /// Effective coalesce window used by the batcher.
    ///
    /// Mirrors Python's
    /// `min(coalesce_ms, max_batch_wait_ms * coalesce_ratio)` exactly
    /// — f64 math on both sides means identical outputs bit-for-bit
    /// within IEEE 754 determinism.
    #[must_use]
    pub fn effective_coalesce_ms(&self) -> f64 {
        f64::min(
            self.coalesce_ms,
            self.max_batch_wait_ms * self.coalesce_ratio,
        )
    }

    /// Python-parity alias for [`Self::max_batch_cost`] mirroring the
    /// Python `max_batch_tokens` property.
    #[must_use]
    pub fn max_batch_tokens(&self) -> u64 {
        self.max_batch_cost
    }
}

fn parse_max_batch_cost(raw: Option<&str>) -> Option<u64> {
    raw.and_then(|s| s.parse::<u64>().ok())
}

impl Default for BatchConfig {
    /// Defaults: most fields mirror Python's `BatchConfig` line-for-line.
    ///
    /// **Two intentional divergences** from Python:
    ///
    /// | Field                | Python default | Rust default | Why diverge |
    /// |----------------------|----------------|--------------|-------------|
    /// | `coalesce_ms`        | 15.0           | **5.0**      | The tight `FetchExpiryController` already flushes the upstream pull-loop on a 2-15 ms quantum, so another 15 ms downstream wait is latency padding. 5 ms keeps a small coalesce window without crossing into under-batching. |
    /// | `max_batch_requests` | 64             | **32**       | Under sustained load of short items the count, not the cost budget, closes the batch, so the cap bounds throughput at `max_batch_requests` items per forward. 32 leaves the cost budget to bound batches of long items; on small text encoders it doubled the sustained rate over 12, and 64 was no better. |
    ///
    /// The divergences are locked by
    /// `tests::defaults_diverge_from_python_intentionally` so Python parity
    /// is not restored by accident; retunes should update this rationale and
    /// the test together.
    ///
    /// `max_request_items` has no Python counterpart and is off: the item
    /// cap cuts a request of more items than the cap, as in Python.
    fn default() -> Self {
        Self {
            max_batch_cost: 16_384,
            max_batch_requests: 32,
            max_batch_wait_ms: 15.0,
            coalesce_ms: 5.0,
            coalesce_ratio: 0.5,
            max_request_items: 0,
            max_batch_loras: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_python_for_non_diverged_fields() {
        let c = BatchConfig::default();
        // Python-parity fields (must NOT silently drift):
        assert_eq!(c.max_batch_cost, 16_384);
        assert!((c.max_batch_wait_ms - 15.0).abs() < f64::EPSILON);
        assert!((c.coalesce_ratio - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn defaults_diverge_from_python_intentionally() {
        // Locks the two intentional divergences from Python defaults.
        // Retunes should update `BatchConfig::default` and this test
        // together so the runtime rationale stays attached to the guard.
        let c = BatchConfig::default();
        // Python's `BatchConfig.coalesce_ms = 15.0`; we ship 5.0.
        assert!(
            (c.coalesce_ms - 5.0).abs() < f64::EPSILON,
            "expected coalesce_ms=5.0 (Rust-side worker default), got {}",
            c.coalesce_ms,
        );
        // Python's `BatchConfig.max_batch_requests = 64`; we ship 32.
        assert_eq!(
            c.max_batch_requests, 32,
            "expected max_batch_requests=32 (Rust-side worker default)"
        );
        // Keeping a request whole past the item cap is opt-in.
        assert_eq!(c.max_request_items, 0);
    }

    #[test]
    fn effective_coalesce_is_min_of_ceiling_and_proportional() {
        let c = BatchConfig {
            coalesce_ms: 15.0,
            max_batch_wait_ms: 10.0, // proportional = 5.0
            coalesce_ratio: 0.5,
            ..BatchConfig::default()
        };
        // proportional wins because 5.0 < 15.0
        assert!((c.effective_coalesce_ms() - 5.0).abs() < f64::EPSILON);
    }

    #[test]
    fn effective_coalesce_ceiling_clamps_upward() {
        let c = BatchConfig {
            coalesce_ms: 2.0,
            max_batch_wait_ms: 100.0, // proportional = 50.0
            coalesce_ratio: 0.5,
            ..BatchConfig::default()
        };
        // ceiling wins because 2.0 < 50.0
        assert!((c.effective_coalesce_ms() - 2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn max_batch_cost_override_parses_only_unsigned_integers() {
        // Same acceptance as the `max_batch_cost` field of
        // `from_env_or_default`: anything else leaves the cap unpinned.
        assert_eq!(parse_max_batch_cost(Some("720000")), Some(720_000));
        assert_eq!(parse_max_batch_cost(Some("16384")), Some(16_384));
        assert_eq!(parse_max_batch_cost(None), None);
        assert_eq!(parse_max_batch_cost(Some("")), None);
        assert_eq!(parse_max_batch_cost(Some("-1")), None);
        assert_eq!(parse_max_batch_cost(Some("16k")), None);
    }

    #[test]
    fn from_lookup_reads_each_batcher_variable() {
        let lookup = |var: &str| -> Option<String> {
            match var {
                "SIE_BATCHER_MAX_BATCH_WAIT_MS" => Some("20".into()),
                "SIE_BATCHER_MAX_BATCH_COST" => Some("32768".into()),
                "SIE_BATCHER_MAX_BATCH_REQUESTS" => Some("64".into()),
                "SIE_BATCHER_COALESCE_MS" => Some("3".into()),
                "SIE_BATCHER_COALESCE_RATIO" => Some("NaN".into()),
                _ => None,
            }
        };
        assert_eq!(
            BatchConfig::from_lookup(&lookup),
            BatchConfig {
                max_batch_cost: 32_768,
                max_batch_requests: 64,
                max_batch_wait_ms: 20.0,
                coalesce_ms: 3.0,
                ..BatchConfig::default()
            }
        );
        assert_eq!(BatchConfig::max_batch_cost_override(&lookup), Some(32_768));
        assert_eq!(BatchConfig::from_lookup(&|_| None), BatchConfig::default());
        assert_eq!(BatchConfig::max_batch_cost_override(&|_| None), None);
    }

    #[test]
    fn max_batch_tokens_alias() {
        let c = BatchConfig {
            max_batch_cost: 4242,
            ..BatchConfig::default()
        };
        assert_eq!(c.max_batch_tokens(), 4242);
    }
}
