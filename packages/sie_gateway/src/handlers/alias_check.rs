//! The aliases of `SIE_GATEWAY_MODEL_ALIASES` that cannot be served.
//!
//! `sie-config` checks an alias when it is written. One from the environment has
//! no such check, so the gateway reports it once the model configs are in.

use tracing::warn;

use crate::handlers::proxy::{
    alias_lora_is_declared, resolve_model_spec_with_aliases, select_alias_lora, AliasLoraRefusal,
};
use crate::queue::publisher::{GenerateParams, WorkParams};
use crate::server::AppState;
use crate::state::model_registry::ResolveError;

/// An alias from the environment that is refused when a request names only the
/// alias, and why.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RefusedAlias {
    pub(crate) alias: String,
    pub(crate) target: String,
    pub(crate) reason: String,
}

/// Every alias the operator set in the environment that is refused with the
/// present model configs, sorted by name. A caller who adds a bundle or a
/// profile to the alias may still be served. An alias that
/// `sie-config` replaces is not in use, and a built-in one is not the
/// operator's to correct.
pub(crate) fn refused_environment_aliases(state: &AppState) -> Vec<RefusedAlias> {
    if !state.model_registry.has_any_models() {
        return Vec::new();
    }
    let distributed = state.model_registry.model_aliases();
    let aliases = &state.config.model_aliases;
    let mut refused: Vec<RefusedAlias> = state
        .config
        .published_model_aliases
        .iter()
        .filter(|alias| !distributed.contains_key(*alias))
        .filter_map(|alias| {
            Some(RefusedAlias {
                reason: refusal_reason(state, alias)?,
                target: aliases.get(alias)?.clone(),
                alias: alias.clone(),
            })
        })
        .collect();
    refused.sort_by(|a, b| a.alias.cmp(&b.alias));
    refused
}

fn refusal_reason(state: &AppState, alias: &str) -> Option<String> {
    let registry = &state.model_registry;
    let resolved = resolve_model_spec_with_aliases(&state.config.model_aliases, alias, |id| {
        registry.resolve_canonical_model_name(id)
    });
    let bundle = (!resolved.bundle.is_empty()).then_some(resolved.bundle.as_str());
    match registry.resolve_bundle(&resolved.model, bundle) {
        Ok(_) => {}
        Err(ResolveError::ModelNotFound(error)) => return Some(error.to_string()),
        Err(ResolveError::BundleConflict(error)) => return Some(error.to_string()),
    }
    let lora = resolved.lora.as_deref()?;
    let model = &resolved.model;
    if !alias_lora_is_declared(state, &resolved) {
        return Some(format!("model '{model}' declares no LoRA '{lora}'"));
    }
    let generates = registry
        .get_model_info(model)?
        .info_extras
        .outputs
        .iter()
        .any(|output| output == "tokens");
    let mut params = WorkParams {
        generate: generates.then(GenerateParams::default),
        ..WorkParams::default()
    };
    let refusal = select_alias_lora(state, &resolved, model, &mut params).err()?;
    Some(if refusal == AliasLoraRefusal::Ambiguous {
        format!("in the adapter options of model '{model}', '{lora}' is the served name of one LoRA and the source of another")
    } else if generates {
        format!(
            "model '{model}' generates text, which selects a LoRA by its served name in lora_paths; '{lora}' is not one"
        )
    } else {
        format!("the source of LoRA '{lora}' of model '{model}' is also the served name of another LoRA")
    })
}

/// Log every alias of the environment that cannot be served.
pub(crate) fn report_refused_environment_aliases(state: &AppState) {
    for refused in refused_environment_aliases(state) {
        warn!(
            alias = %refused.alias,
            target = %refused.target,
            reason = %refused.reason,
            "alias from SIE_GATEWAY_MODEL_ALIASES is refused when a request names only the alias"
        );
    }
}
