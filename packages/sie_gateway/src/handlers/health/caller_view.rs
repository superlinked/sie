//! The cluster status as one caller may see it.
//!
//! The operational routes list the models workers hold and the generation
//! work pending for each. When a deployment installs a model access policy,
//! they name only the models that policy lets the caller see, as `/v1/models`
//! does. A route the gateway lets through without authentication answers as
//! for an anonymous caller.

use axum::http::Extensions;

use crate::middleware::auth::skips_authentication;
use crate::queue::publisher::PendingGenerationSnapshot;
use crate::server::AppState;
use crate::types::worker::ClusterStatus;

/// The extensions the access policy judges a request for `path` by: the
/// request's own when the gateway authenticated it, and none otherwise.
pub(super) fn judged_extensions(state: &AppState, path: &str, ext: &Extensions) -> Extensions {
    if skips_authentication(&state.config, path) {
        Extensions::new()
    } else {
        ext.clone()
    }
}

/// `cluster` and `pending` without the models the caller in `ext` may not
/// see. Unchanged when the deployment installs no access policy.
pub(super) fn for_caller(
    state: &AppState,
    ext: &Extensions,
    mut cluster: ClusterStatus,
    mut pending: PendingGenerationSnapshot,
) -> (ClusterStatus, PendingGenerationSnapshot) {
    let Some(policy) = state.model_access_policy.as_ref() else {
        return (cluster, pending);
    };
    // Workers report the ids they load. The policy judges registry names, as
    // `/v1/models` passes them.
    let visible = |model: &str| {
        let name = state
            .model_registry
            .resolve_canonical_model_name(model)
            .unwrap_or_else(|| model.to_string());
        policy.visible(&name, ext)
    };
    cluster.models.retain(|model| visible(&model.name));
    cluster.models_loaded = cluster.models.len() as i32;
    for worker in &mut cluster.workers {
        worker.loaded_models.retain(|model| visible(model));
        worker.unsupported_models.retain(|model| visible(model));
        // A profile observation names its model, and its contract and identity
        // digests describe it, so a hidden model's observation goes whole.
        let children = worker
            .numerical_process_inventory
            .iter_mut()
            .flat_map(|inventory| inventory.children.iter_mut());
        for snapshot in children.filter_map(|child| child.snapshot.as_mut()) {
            snapshot
                .profiles
                .retain(|profile| visible(&profile.model_id));
        }
    }
    pending
        .groups
        .retain(|group| visible(&group.display_model) && visible(&group.model));
    pending.total = pending.groups.iter().map(|group| group.count).sum();
    (cluster, pending)
}
