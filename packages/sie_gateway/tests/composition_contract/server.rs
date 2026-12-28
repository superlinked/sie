//! `composition::server`: the router, its state and the policies a
//! composition implements.

use sie_gateway::composition::server::{
    self, AppState, AuditPlacement, GenerationRequestIntent, GenerationRoutePolicy,
    GovernedGenerationRoute, LaneBacklogMode, ModelAccessPolicy, RemoteRouteReason, SealedAdapter,
    SealedAdapterFuture, SealedGeneration, SealedGenerationFuture, SealedRoute,
};

#[test]
fn paths_resolve() {
    let _: Option<AuditPlacement> = None;
    let _: Option<LaneBacklogMode> = None;
    let _ = server::create_router_core;
    let _ = server::spawn_keda_capacity_reconciler;
}

/// A model access policy outside the crate, with every method of the trait.
struct ContractAccessPolicy;

impl ModelAccessPolicy for ContractAccessPolicy {
    fn visible(&self, _resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        unimplemented!()
    }

    fn serving_refusal(
        &self,
        _resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<axum::response::Response> {
        unimplemented!()
    }

    fn sealed_route(
        &self,
        _resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<SealedRoute> {
        unimplemented!()
    }

    fn sealed_adapter<'a>(
        &'a self,
        _resolved_model: &'a str,
        _ext: &'a axum::http::Extensions,
    ) -> SealedAdapterFuture<'a> {
        unimplemented!()
    }

    fn sealed_generation<'a>(
        &'a self,
        _resolved_model: &'a str,
        _ext: &'a axum::http::Extensions,
    ) -> SealedGenerationFuture<'a> {
        unimplemented!()
    }

    fn generation_route_policy(&self) -> Option<&dyn GenerationRoutePolicy> {
        unimplemented!()
    }

    fn remote_route_admitted(
        &self,
        _model: &str,
        _remote_model: &str,
        _reason: RemoteRouteReason,
        _ext: &axum::http::Extensions,
    ) -> bool {
        unimplemented!()
    }
}

/// A generation route policy outside the crate, with every method of the
/// trait.
struct ContractRoutePolicy;

impl GenerationRoutePolicy for ContractRoutePolicy {
    fn resolve(
        &self,
        _customer_model: &str,
        _intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        unimplemented!()
    }

    fn resolve_remote(
        &self,
        _customer_model: &str,
        _intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        unimplemented!()
    }
}

#[test]
fn composition_policies_are_the_crate_policies() {
    let _: Box<dyn ModelAccessPolicy> = Box::new(ContractAccessPolicy);
    let _: Box<dyn GenerationRoutePolicy> = Box::new(ContractRoutePolicy);
}

#[test]
fn literal_built_structs_keep_their_fields() {
    let _ = |value: AppState| {
        let AppState {
            registry,
            config,
            model_registry,
            pool_manager,
            work_publisher,
            lane_backlog_source,
            demand_tracker,
            model_access_policy,
            config_epoch,
        } = value;
        AppState {
            registry,
            config,
            model_registry,
            pool_manager,
            work_publisher,
            lane_backlog_source,
            demand_tracker,
            model_access_policy,
            config_epoch,
        }
    };
    let _ = |value: GovernedGenerationRoute| {
        let GovernedGenerationRoute {
            model,
            bundle,
            pool,
            machine_profile,
        } = value;
        GovernedGenerationRoute {
            model,
            bundle,
            pool,
            machine_profile,
        }
    };
    let _ = |value: SealedAdapter| {
        let SealedAdapter {
            adapter_path,
            labels,
        } = value;
        SealedAdapter {
            adapter_path,
            labels,
        }
    };
    let _ = |value: SealedGeneration| {
        let SealedGeneration { grammar, tools } = value;
        SealedGeneration { grammar, tools }
    };
    let _ = |value: SealedRoute| {
        let SealedRoute {
            engine,
            bundle,
            pool,
            machine_profile,
        } = value;
        SealedRoute {
            engine,
            bundle,
            pool,
            machine_profile,
        }
    };
}
