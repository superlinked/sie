//! Restores model configs to a worker process that was replaced.
//!
//! Kubernetes restarts a crashed worker container without restarting the
//! sidecar. The new process starts with the models of its image and none of
//! the configs the sidecar delivered at run time. `sie-config` did not change,
//! so neither the delta subscriber nor the export reconciler sends them again.
//!
//! The configs come from the sidecar's own record of what the previous process
//! held, so a restore needs no request to `sie-config` and leaves the applied
//! epoch and hash as they are.

use std::sync::Arc;

use tokio::task::JoinHandle;

use crate::backend::AdapterWorkerPool;
use crate::config_subscriber::ConfigApplyState;

/// Spawn the restore task. The caller owns the returned handle and aborts it on
/// shutdown.
pub fn spawn(pool: Arc<AdapterWorkerPool>, state: Arc<ConfigApplyState>) -> JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            pool.configs_lost().await;
            // The shared side of the barrier excludes config applies without
            // stopping inference on the other children. The replaced child is
            // not ready, and a restore does not change the committed hash.
            let _execution_guard = state.lock_execution().await;
            if let Some(models) = pool.restore_replaced_children().await {
                state.set_unsupported_models(models);
            }
        }
    })
}
