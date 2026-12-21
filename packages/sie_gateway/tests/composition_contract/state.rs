//! `composition::state`.

use std::path::Path;

use sie_gateway::composition::state::{
    self, config_poller, spawn_bootstrap_retry, BundleConfigHashesHash, BundlesHash, ConfigEpoch,
    DemandTracker, ModelRegistry, ModelRegistryGeneration, PhysicalLaneCatalog, PoolManager,
    WorkerRegistry, DEFAULT_POOL_NAME, MAX_MODEL_SEQUENCE_LENGTH,
};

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
    let _ = state::MAX_MODEL_SEQUENCE_LENGTH;
    let _ = MAX_MODEL_SEQUENCE_LENGTH;
    let _ = |dir: &Path| ModelRegistry::new(dir, dir, false);
    let _ = |dir: &Path| ModelRegistry::with_threshold_routing(dir, dir, false, false);
    let _: Option<ModelRegistryGeneration> = None;
    let _ = PoolManager::new;
    let _ = DEFAULT_POOL_NAME;
    let _ = WorkerRegistry::new;
}
