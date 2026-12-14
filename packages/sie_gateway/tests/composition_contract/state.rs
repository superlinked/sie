//! `sie_gateway::state`.

use std::path::Path;

use sie_gateway::state::bundle_config_hashes_hash::BundleConfigHashesHash;
use sie_gateway::state::bundles_hash::BundlesHash;
use sie_gateway::state::config_bootstrap::spawn_bootstrap_retry;
use sie_gateway::state::config_epoch::ConfigEpoch;
use sie_gateway::state::config_poller;
use sie_gateway::state::demand_tracker::{DemandTracker, PhysicalLaneCatalog};
use sie_gateway::state::model_registry::{
    self, ModelRegistry, ModelRegistryGeneration, MAX_MODEL_SEQUENCE_LENGTH,
};
use sie_gateway::state::pool_manager::{PoolManager, DEFAULT_POOL_NAME};
use sie_gateway::state::worker_registry::WorkerRegistry;

#[test]
fn paths_resolve() {
    let _: Option<BundleConfigHashesHash> = None;
    let _: Option<BundlesHash> = None;
    let _ = spawn_bootstrap_retry;
    let _ = ConfigEpoch::new;
    let _ = config_poller::DEFAULT_POLL_INTERVAL;
    let _ = config_poller::spawn;
    let _ = DemandTracker::new;
    let _ = |lanes: Vec<(String, String, String)>| PhysicalLaneCatalog::try_from_raw(lanes);
    let _ = model_registry::MAX_MODEL_SEQUENCE_LENGTH;
    let _ = MAX_MODEL_SEQUENCE_LENGTH;
    let _ = |dir: &Path| ModelRegistry::new(dir, dir, false);
    let _ = |dir: &Path| ModelRegistry::with_threshold_routing(dir, dir, false, false);
    let _: Option<ModelRegistryGeneration> = None;
    let _ = PoolManager::new;
    let _ = DEFAULT_POOL_NAME;
    let _ = WorkerRegistry::new;
}
