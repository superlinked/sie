use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use crate::handlers::model_suggestions::shown_model;
use crate::handlers::proxy::{
    alias_lora_is_declared, parse_model_spec, served_alias_lora, split_alias_target,
    ResolvedModelSpec,
};
use crate::server::AppState;
use crate::state::model_registry::ModelRegistry;
use crate::types::model::{ModelEntry, ModelInfoExtras};

/// Stable `created` timestamp stamped on the OpenAI-shaped model
/// objects. SIE has no per-model creation time and OpenAI clients only
/// use the field for display/sorting, so a fixed epoch keeps the
/// response deterministic (matches the value the demo nginx shim used).
const OPENAI_MODEL_CREATED_TS: i64 = 1_700_000_000;
/// `owned_by` value on OpenAI-shaped model objects.
const OPENAI_MODEL_OWNER: &str = "sie";

/// Build one OpenAI-shaped model object (`{id, object, created,
/// owned_by}`). `id` matches the string `/v1/chat/completions` accepts
/// as `model`, so a vanilla OpenAI client can list-then-call.
fn openai_model_object(name: &str) -> Value {
    json!({
        "id": name,
        "object": "model",
        "created": OPENAI_MODEL_CREATED_TS,
        "owned_by": OPENAI_MODEL_OWNER,
    })
}

#[utoipa::path(
    get,
    path = "/v1/models",
    tag = "models",
    responses((status = 200, description = "Models visible to this gateway replica", body = crate::openapi::ModelsResponse))
)]
pub async fn get_models(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
) -> impl IntoResponse {
    let ext = req.extensions();
    let model_workers =
        canonical_worker_models(state.registry.get_models().await, &state.model_registry);

    let model_names: BTreeSet<String> = state
        .model_registry
        .list_models()
        .into_iter()
        .chain(model_workers.keys().cloned())
        // #1841 org-scoped visibility: drop models this caller cannot see (other
        // orgs' custom models), so the listing carries no cross-org existence
        // oracle. No-op in OSS self-host (policy is None).
        .filter(|name| {
            state
                .model_access_policy
                .as_ref()
                .is_none_or(|p| p.visible(name, ext))
        })
        .collect();
    let aliases_by_target = published_aliases_by_target(state.as_ref());
    let models: Vec<serde_json::Value> = model_names
        .iter()
        .map(|name| {
            let worker_urls = model_workers.get(name).cloned().unwrap_or_default();
            let loaded = !worker_urls.is_empty();
            let mut body = match state.model_registry.get_model_info(name) {
                Some(entry) => model_info_for_caller(state.as_ref(), &entry, loaded, ext),
                None => worker_only_model_info(name, loaded),
            };
            attach_model_revision(&mut body, state.as_ref(), name);
            attach_pending_generation(&mut body, state.as_ref(), name);
            attach_model_aliases(&mut body, &aliases_by_target, name);
            body
        })
        .collect();

    // Hybrid response: the native `models` array (consumed by the SIE
    // Python/TS SDKs) plus the OpenAI list shape (`object` + `data`)
    // that vanilla OpenAI clients and Open WebUI expect for model
    // discovery. Emitting both keeps existing SDK consumers working
    // while removing the need for an external OpenAI-shape shim.
    let data: Vec<Value> = model_names
        .iter()
        .map(|name| openai_model_object(name))
        .collect();

    (
        StatusCode::OK,
        Json(json!({
            "object": "list",
            "data": data,
            "models": models,
        })),
    )
        .into_response()
}

/// A model as the caller in `ext` may see it. When the caller may not see the
/// remote profile that the model's routing names, the model is shown without
/// that profile and without the routing, like a model that has no remote
/// route.
fn model_info_for_caller(
    state: &AppState,
    entry: &ModelEntry,
    loaded: bool,
    ext: &axum::http::Extensions,
) -> Value {
    let mut body = entry.to_model_info_value(loaded);
    let Some((remote_model, profile)) = entry.routed_remote_profile() else {
        return body;
    };
    let hidden = state
        .model_access_policy
        .as_ref()
        .is_some_and(|policy| !policy.visible(&remote_model, ext));
    if hidden {
        body["routing"] = ModelEntry::no_routing_value();
        leave_out_profile(&mut body, profile);
    }
    body
}

/// Leave `profile` out of a model's JSON: its entry in `profiles`, its LoRA
/// adapters, and every adapter name in the union that no other profile
/// declares. An emptied map or union becomes `null`, as for a model that
/// declares none.
fn leave_out_profile(body: &mut Value, profile: &str) {
    if let Some(profiles) = body["profiles"].as_object_mut() {
        profiles.remove(profile);
    }
    let capabilities = &mut body["capabilities"];
    let (retained, emptied) = {
        let Some(per_profile) = capabilities["profile_lora_adapters"].as_object_mut() else {
            return;
        };
        if per_profile.remove(profile).is_none() {
            return;
        }
        let retained: HashSet<String> = per_profile
            .values()
            .filter_map(Value::as_array)
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        (retained, per_profile.is_empty())
    };
    if emptied {
        capabilities["profile_lora_adapters"] = Value::Null;
    }
    let union: Vec<Value> = capabilities["lora_adapters"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|name| name.as_str().is_some_and(|name| retained.contains(name)))
        .cloned()
        .collect();
    capabilities["lora_adapters"] = if union.is_empty() {
        Value::Null
    } else {
        Value::Array(union)
    };
}

/// Detail counterpart to `get_models`.
#[utoipa::path(
    get,
    path = "/v1/models/{model}",
    tag = "models",
    params(("model" = String, Path, description = "Model id; percent-encode slashes when using OpenAPI-generated clients")),
    responses(
        (status = 200, description = "Model detail", body = crate::openapi::ModelInfoWire),
        (status = 404, description = "Model not found", body = crate::openapi::OpenAIErrorEnvelope)
    )
)]
pub async fn get_model(
    Path(model): Path<String>,
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    let model_entry = state.model_registry.get_model_info(&model);
    let known_in_registry = model_entry.is_some();
    // Own the canonical name so it stays valid after `model_entry` is
    // moved into the body match below.
    let canonical_model: String = model_entry
        .as_ref()
        .map(|entry| entry.name.clone())
        .unwrap_or_else(|| model.clone());
    // #1841 org-scoped visibility: a model this caller cannot see 404s exactly
    // like an unknown one (no cross-org existence oracle). No-op in OSS.
    if state
        .model_access_policy
        .as_ref()
        .is_some_and(|p| !p.visible(&canonical_model, req.extensions()))
    {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "detail": {
                    "code": "MODEL_NOT_FOUND",
                    "message": format!("Model '{}' not found", shown_model(&model)),
                }
            })),
        )
            .into_response();
    }
    let bundles = state.model_registry.get_model_bundles(&model);
    let model_workers =
        canonical_worker_models(state.registry.get_models().await, &state.model_registry);
    let worker_urls = model_workers
        .get(canonical_model.as_str())
        .cloned()
        .unwrap_or_default();

    if !known_in_registry && bundles.is_empty() && worker_urls.is_empty() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "detail": {
                    "code": "MODEL_NOT_FOUND",
                    "message": format!("Model '{}' not found", shown_model(&model)),
                }
            })),
        )
            .into_response();
    }

    let loaded = !worker_urls.is_empty();
    let mut body = match model_entry {
        Some(entry) => model_info_for_caller(state.as_ref(), &entry, loaded, req.extensions()),
        None => worker_only_model_info(&model, loaded),
    };

    // Additive OpenAI compatibility: merge the OpenAI model-object
    // fields (`id`/`object`/`created`/`owned_by`) into the native
    // detail payload so a vanilla OpenAI client's "retrieve model"
    // call works. `id` is the canonical model name — the same string
    // `/v1/chat/completions` accepts. Native consumers ignore the
    // extra keys.
    if let Some(map) = body.as_object_mut() {
        if let Value::Object(openai_fields) = openai_model_object(&canonical_model) {
            for (k, v) in openai_fields {
                map.entry(k).or_insert(v);
            }
        }
    }
    attach_model_revision(&mut body, state.as_ref(), &canonical_model);
    attach_pending_generation(&mut body, state.as_ref(), &canonical_model);
    // Reached only after the same #1841 visibility gate the listing applies,
    // so a detail hit on an invisible model 404s before this line.
    attach_model_aliases(
        &mut body,
        &published_aliases_by_target(state.as_ref()),
        &canonical_model,
    );

    (StatusCode::OK, Json(body)).into_response()
}

/// Reverse the alias table once: canonical target -> its published aliases.
///
/// Built per request rather than per model — the map is small and the listing
/// walks hundreds of entries. Only [`Config::published_model_aliases`] members
/// and control-plane aliases appear, so the compiled-in `code`/`sql`/`guard` routing defaults stay
/// private (#2843); publishing them would name a model absent from the managed
/// catalog and freeze an internal default into public contract.
///
/// Nothing here decides VISIBILITY. The caller attaches aliases only to models
/// that already survived the `#1841` org filter, so an alias pointing at a
/// model this caller cannot see is never emitted — there is no listing in
/// which to emit it. That ordering is the whole guard; keep it.
fn published_aliases_by_target(state: &AppState) -> PublishedAliases {
    let mut by_target = PublishedAliases::new();
    for (alias, target) in state.model_aliases().iter() {
        if !state.publishes_model_alias(alias) {
            continue;
        }
        // Keyed by the model the target resolves to, as a request through
        // the alias would, so a `bundle:/model` or `model:profile` target
        // lands on the listed model.
        let (spec, lora) = split_alias_target(target);
        let (bundle, model) = parse_model_spec(spec);
        let resolved = ResolvedModelSpec {
            bundle,
            model: state
                .model_registry
                .resolve_canonical_model_name(&model)
                .unwrap_or(model),
            lora: lora.map(str::to_string),
        };
        // A request through an alias whose LoRA the model lacks is not found.
        if alias_lora_is_declared(state, &resolved) {
            let lora = served_alias_lora(state, &resolved);
            by_target
                .entry(resolved.model)
                .or_default()
                .insert(alias.clone(), lora);
        }
    }
    by_target
}

/// Canonical target -> its published aliases, in order, each with the LoRA it pins.
type PublishedAliases = HashMap<String, BTreeMap<String, Option<String>>>;

fn attach_model_aliases(body: &mut Value, by_target: &PublishedAliases, model: &str) {
    // Always emit the key, even when empty: a consumer distinguishing "no
    // aliases" from "this gateway predates the field" needs the difference to
    // be in the payload, not in its absence.
    let aliases = by_target.get(model).cloned().unwrap_or_default();
    if let Some(map) = body.as_object_mut() {
        map.insert(
            "aliases".to_string(),
            json!(aliases.keys().collect::<Vec<_>>()),
        );
        let loras: BTreeMap<_, _> = aliases
            .iter()
            .filter_map(|(alias, lora)| Some((alias, lora.as_ref()?)))
            .collect();
        if !loras.is_empty() {
            map.insert("alias_loras".to_string(), json!(loras));
        }
    }
}

fn attach_model_revision(body: &mut Value, state: &AppState, model: &str) {
    let Some(revision) = state.model_registry.get_model_revision(model) else {
        return;
    };
    if let Some(map) = body.as_object_mut() {
        map.insert("revision".to_string(), json!(revision));
    }
}

fn attach_pending_generation(body: &mut Value, state: &AppState, model: &str) {
    let pending_generation = state
        .work_publisher
        .as_ref()
        .map(|publisher| publisher.pending_generation_for_model(model))
        .unwrap_or_default();
    if let Some(map) = body.as_object_mut() {
        map.insert("pending_generation".to_string(), json!(pending_generation));
    }
}

fn canonical_worker_models(
    model_workers: HashMap<String, Vec<String>>,
    model_registry: &ModelRegistry,
) -> HashMap<String, Vec<String>> {
    let mut normalized: HashMap<String, Vec<String>> = HashMap::new();
    for (model, urls) in model_workers {
        let canonical = model_registry
            .get_model_info(&model)
            .map(|entry| entry.name)
            .unwrap_or(model);
        normalized.entry(canonical).or_default().extend(urls);
    }
    normalized
}

/// ``ModelInfo``-shaped JSON when workers advertise a model id that is not
/// present in the local registry snapshot (bootstrap / race window).
fn worker_only_model_info(name: &str, loaded: bool) -> Value {
    ModelEntry {
        name: name.to_string(),
        canonical_base_model: name.to_string(),
        canonical_profile: "default".to_string(),
        pool: None,
        bundles: Vec::new(),
        adapter_modules: HashSet::new(),
        profile_names: HashSet::new(),
        profile_configs: HashMap::new(),
        info_extras: ModelInfoExtras {
            inputs: Vec::new(),
            outputs: Vec::new(),
            declared_tasks: None,
            dims: HashMap::new(),
            max_sequence_length: None,
            revision: None,
            description: None,
            release_date: None,
            routing: None,
            max_output_tokens: None,
            profile_max_output_tokens: HashMap::new(),
            context_length: None,
            profile_context_length: HashMap::new(),
            reasoning_effort: None,
            profile_reasoning_effort: HashMap::new(),
            declares_no_reasoning: false,
            grammar_capabilities: None,
            streaming_supported: None,
            chat_supported: None,
            grammar_profile: None,
            profile_parents: HashMap::new(),
            tools_supported: None,
            code: false,
            sql: false,
            guard: false,
            lora_adapters: None,
            profile_lora_adapters: None,
        },
    }
    .to_model_info_value(loaded)
}

#[cfg(test)]
mod route_tests {
    use std::collections::{BTreeSet, HashMap};
    use std::sync::Arc;
    use std::time::Duration;

    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use axum::response::Response;
    use axum::Router;
    use tower::ServiceExt;

    use crate::config::Config;
    use crate::server::{create_router, AppState};
    use crate::state::demand_tracker::DemandTracker;
    use crate::state::model_registry::ModelRegistry;
    use crate::state::pool_manager::PoolManager;
    use crate::state::worker_registry::WorkerRegistry;
    use crate::types::model::{ModelConfig, ProfileConfig};
    use crate::types::worker::WorkerStatusMessage;

    fn test_config(bundles_dir: &str, models_dir: &str) -> Config {
        Config {
            host: "127.0.0.1".to_string(),
            port: 0,
            worker_urls: Vec::new(),
            use_kubernetes: false,
            k8s_namespace: "default".to_string(),
            k8s_service: "sie-worker".to_string(),
            k8s_port: 8080,
            health_mode: "ws".to_string(),
            nats_url: String::new(),
            nats_user: String::new(),
            nats_password: String::new(),
            nats_config_trusted_producers: vec!["sie-config".to_string()],
            auth_mode: "none".to_string(),
            auth_tokens: Vec::new(),
            admin_token: String::new(),
            auth_exempt_operational: false,
            log_level: "info".to_string(),
            json_logs: false,
            enable_pools: false,
            hot_reload: false,
            watch_polling: false,
            multi_router: false,
            request_timeout: 30.0,
            max_item_text_bytes: 2 * 1024 * 1024,
            max_stream_pending: 50_000,
            max_lane_in_flight_items:
                crate::queue::lane_admission::DEFAULT_MAX_LANE_IN_FLIGHT_ITEMS,
            lane_backpressure_enforce: false,
            stream_max_age_s: 1_800,
            stream_storage: crate::config::StreamStorage::Memory,
            stream_num_replicas: 1,
            configured_gpus: Vec::new(),
            gpu_profile_map: HashMap::new(),
            configured_physical_lanes: Default::default(),
            static_queue_pools: Vec::new(),
            model_aliases: HashMap::new(),
            published_model_aliases: Default::default(),
            retired_models: HashMap::new(),
            bundles_dir: bundles_dir.to_string(),
            models_dir: models_dir.to_string(),
            payload_store_url: String::new(),
            public_base_url: None,
            config_service_url: None,
            config_service_token: None,
            config_modal_proxy_token: None,
        }
    }

    // Returned tempdirs must outlive the router so they drop after the test.
    async fn build_router_with_state(
    ) -> (Router, Arc<AppState>, tempfile::TempDir, tempfile::TempDir) {
        build_router_with_aliases(HashMap::new(), Vec::new()).await
    }

    /// `build_router_with_state` with an alias table. `published` names the
    /// subset `/v1/models` may advertise; anything in `aliases` but not in
    /// `published` still RESOLVES and stays unlisted, which is exactly how the
    /// compiled-in `code`/`sql`/`guard` built-ins behave (#2843).
    async fn build_router_with_aliases(
        aliases: HashMap<String, String>,
        published: Vec<&str>,
    ) -> (Router, Arc<AppState>, tempfile::TempDir, tempfile::TempDir) {
        let bundles_dir = tempfile::TempDir::new().unwrap();
        let models_dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            bundles_dir.path().join("default.yaml"),
            "name: default\nadapters:\n  - module\ndefault: true\n",
        )
        .unwrap();
        std::fs::write(
            bundles_dir.path().join("candle.yaml"),
            "name: candle\npriority: 30\nengine: candle\nadapters:\n  - sie_server_rust.adapters.candle\n",
        )
        .unwrap();

        let mut base = test_config(
            bundles_dir.path().to_str().unwrap(),
            models_dir.path().to_str().unwrap(),
        );
        base.model_aliases = aliases;
        base.published_model_aliases = published.into_iter().map(|name| name.to_string()).collect();
        let config = Arc::new(base);
        let model_registry = Arc::new(ModelRegistry::new(
            bundles_dir.path(),
            models_dir.path(),
            true,
        ));
        let state = Arc::new(AppState {
            registry: Arc::new(WorkerRegistry::new(Duration::from_secs(30), None)),
            config: Arc::clone(&config),
            model_registry,
            pool_manager: Arc::new(PoolManager::new(Vec::new())),
            work_publisher: None,
            lane_backlog_source: None,
            demand_tracker: Arc::new(DemandTracker::new(Default::default())),
            config_epoch: crate::state::config_epoch::ConfigEpoch::new(),
            model_access_policy: None,
        });
        let router = create_router(Arc::clone(&state), config);
        (router, state, bundles_dir, models_dir)
    }

    fn seed_model(state: &AppState, model_id: &str) {
        let mut profiles = HashMap::new();
        profiles.insert(
            "default".to_string(),
            ProfileConfig {
                kv_budget_tokens: None,
                max_output_tokens: None,
                grammar_profile: None,
                chat_template_kwargs: None,
                reasoning_effort: None,
                adapter_path: Some("module:Adapter".to_string()),
                max_batch_tokens: Some(4096),
                compute_precision: None,
                adapter_options: None,
                extends: None,
            },
        );
        state
            .model_registry
            .add_model_config(ModelConfig {
                name: model_id.to_string(),
                hf_revision: None,
                description: None,
                release_date: None,
                routing: None,
                adapter_module: None,
                default_bundle: None,
                pool: None,
                profiles,
                inputs: None,
                tasks: None,
                max_sequence_length: None,
            })
            .unwrap();
    }

    fn seed_candle_variant_model(state: &AppState, model_id: &str) {
        let mut profiles = HashMap::new();
        profiles.insert(
            "default".to_string(),
            ProfileConfig {
                kv_budget_tokens: None,
                max_output_tokens: None,
                grammar_profile: None,
                chat_template_kwargs: None,
                reasoning_effort: None,
                adapter_path: Some("module:Adapter".to_string()),
                max_batch_tokens: Some(4096),
                compute_precision: None,
                adapter_options: None,
                extends: None,
            },
        );
        profiles.insert(
            "candle".to_string(),
            ProfileConfig {
                kv_budget_tokens: None,
                max_output_tokens: None,
                grammar_profile: None,
                chat_template_kwargs: None,
                reasoning_effort: None,
                adapter_path: Some(
                    "sie_server_rust.adapters.candle:CandleEmbeddingAdapter".to_string(),
                ),
                max_batch_tokens: Some(4096),
                compute_precision: None,
                adapter_options: None,
                extends: None,
            },
        );
        state
            .model_registry
            .add_model_config(ModelConfig {
                name: model_id.to_string(),
                hf_revision: None,
                description: None,
                release_date: None,
                routing: None,
                adapter_module: None,
                default_bundle: None,
                pool: None,
                profiles,
                inputs: None,
                tasks: None,
                max_sequence_length: None,
            })
            .unwrap();
    }

    fn seed_profile_only_candle_model(state: &AppState, model_id: &str) {
        let mut profiles = HashMap::new();
        profiles.insert(
            "candle".to_string(),
            ProfileConfig {
                kv_budget_tokens: None,
                max_output_tokens: None,
                grammar_profile: None,
                chat_template_kwargs: None,
                reasoning_effort: None,
                adapter_path: Some(
                    "sie_server_rust.adapters.candle:CandleEmbeddingAdapter".to_string(),
                ),
                max_batch_tokens: Some(4096),
                compute_precision: None,
                adapter_options: None,
                extends: None,
            },
        );
        state
            .model_registry
            .add_model_config(ModelConfig {
                name: model_id.to_string(),
                hf_revision: None,
                description: None,
                release_date: None,
                routing: None,
                adapter_module: None,
                default_bundle: None,
                pool: None,
                profiles,
                inputs: None,
                tasks: None,
                max_sequence_length: None,
            })
            .unwrap();
    }

    // End-to-end through the routing entry point (proxy::resolve_model_and_bundle),
    // not just the pure resolver: a `sql` job alias whose target carries a BF16
    // bundle routes model="sql" to that bundle, a `code` alias to the FP8 bundle
    // of the SAME base model, an explicit caller bundle overrides the alias, and
    // an alias pointing at a bundle the model isn't registered under is a hard
    // error (not a silent FP8 fallback). Validates the #1184 precision-routing
    // mechanism against a real AppState + ModelRegistry.
    #[test]
    fn test_resolve_model_and_bundle_alias_carries_precision_bundle() {
        let bundles_dir = tempfile::TempDir::new().unwrap();
        let models_dir = tempfile::TempDir::new().unwrap();
        // Two bundles sharing the seeded model's adapter → the model lives in both.
        for name in ["fp8-pytorch", "bf16-pytorch"] {
            std::fs::write(
                bundles_dir.path().join(format!("{name}.yaml")),
                format!("name: {name}\nadapters:\n  - module\n"),
            )
            .unwrap();
        }

        let mut config = test_config(
            bundles_dir.path().to_str().unwrap(),
            models_dir.path().to_str().unwrap(),
        );
        config.model_aliases = HashMap::from([
            ("sql".to_string(), "bf16-pytorch:/test/model".to_string()),
            ("code".to_string(), "fp8-pytorch:/test/model".to_string()),
            ("broken".to_string(), "ghost-bundle:/test/model".to_string()),
        ]);
        let config = Arc::new(config);
        let model_registry = Arc::new(ModelRegistry::new(
            bundles_dir.path(),
            models_dir.path(),
            true,
        ));
        let state = AppState {
            registry: Arc::new(WorkerRegistry::new(Duration::from_secs(30), None)),
            config: Arc::clone(&config),
            model_registry,
            pool_manager: Arc::new(PoolManager::new(Vec::new())),
            work_publisher: None,
            lane_backlog_source: None,
            demand_tracker: Arc::new(DemandTracker::new(Default::default())),
            config_epoch: crate::state::config_epoch::ConfigEpoch::new(),
            model_access_policy: None,
        };
        seed_model(&state, "test/model");

        use crate::handlers::proxy::resolve_model_and_bundle;
        let resolve = |spec: &str| {
            resolve_model_and_bundle(&state, spec, &axum::http::Extensions::new())
                .ok()
                .map(|(resolved, bundle)| (resolved.model, bundle))
        };
        // sql -> BF16 bundle; code -> FP8 bundle (same base model, different precision).
        assert_eq!(
            resolve("sql").unwrap(),
            ("test/model".to_string(), "bf16-pytorch".to_string()),
        );
        assert_eq!(
            resolve("code").unwrap(),
            ("test/model".to_string(), "fp8-pytorch".to_string()),
        );
        // An explicit caller bundle overrides the alias's bundle.
        assert_eq!(
            resolve("fp8-pytorch:/sql").unwrap(),
            ("test/model".to_string(), "fp8-pytorch".to_string()),
        );
        // Alias -> a bundle the model isn't registered under: hard 409, no fallback.
        assert!(resolve("broken").is_none());
    }

    /// Seed a multi-profile model whose profiles declare disjoint LoRA
    /// adapter sets. Used to exercise the per-profile lora_adapter
    /// scoping behavior introduced for M10.
    fn seed_multi_profile_lora_model(state: &AppState, model_id: &str) {
        let mut profiles = HashMap::new();
        profiles.insert(
            "default".to_string(),
            ProfileConfig {
                kv_budget_tokens: None,
                max_output_tokens: None,
                grammar_profile: None,
                chat_template_kwargs: None,
                reasoning_effort: None,
                adapter_path: Some("module:Adapter".to_string()),
                max_batch_tokens: Some(4096),
                compute_precision: None,
                adapter_options: Some(serde_json::json!({
                    "loadtime": {
                        "lora_paths": {
                            "a1": "acme/a1",
                            "a2": "acme/a2",
                        }
                    }
                })),
                extends: None,
            },
        );
        profiles.insert(
            "a100".to_string(),
            ProfileConfig {
                kv_budget_tokens: None,
                max_output_tokens: None,
                grammar_profile: None,
                chat_template_kwargs: None,
                reasoning_effort: None,
                adapter_path: Some("module:Adapter".to_string()),
                max_batch_tokens: Some(8192),
                compute_precision: None,
                adapter_options: Some(serde_json::json!({
                    "loadtime": {
                        "lora_paths": {
                            "b1": "acme/b1",
                        }
                    }
                })),
                extends: None,
            },
        );
        // Pass the raw profiles via the YAML tasks field so
        // ``ModelInfoExtras::from_yaml_raw`` picks the lora_paths up.
        // ``add_model_config`` re-serializes ModelConfig to YAML
        // internally, so this just sets up the right shape.
        state
            .model_registry
            .add_model_config(ModelConfig {
                name: model_id.to_string(),
                hf_revision: None,
                description: None,
                release_date: None,
                routing: None,
                adapter_module: None,
                default_bundle: None,
                pool: None,
                profiles,
                inputs: None,
                tasks: Some(serde_saphyr::from_str("generate: {}").unwrap()),
                max_sequence_length: None,
            })
            .unwrap();
    }

    fn worker_msg(name: &str, loaded_models: Vec<String>) -> WorkerStatusMessage {
        WorkerStatusMessage {
            supports_execution_authority_v1: false,
            supports_numerical_admission_v1: false,
            supports_numerical_admission_subject_v1: false,
            name: name.into(),
            gpu_count: 1,
            total_gpu_slots: None,
            ready_gpu_slots: None,
            machine_profile: "A100".into(),
            bundle: "default".into(),
            bundle_config_hash: String::new(),
            ready: true,
            loaded_models,
            loading_models: Vec::new(),
            queue_depth: Some(0),
            pending_cost: None,
            inflight_batches: None,
            models: Vec::new(),
            memory_used_bytes: Some(0),
            memory_total_bytes: Some(0),
            gpus: Vec::new(),
            pool_name: String::new(),
            saturated: false,
            terminated: false,
            numerical_process_inventory: None,
            unsupported_models: Vec::new(),
        }
    }

    async fn body_json(response: Response) -> serde_json::Value {
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn test_list_models_returns_seeded_model() {
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_model(&state, "BAAI/bge-m3");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        let models = body["models"].as_array().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["name"], "BAAI/bge-m3");
        assert_eq!(models[0]["loaded"], false);
        assert_eq!(models[0]["pending_generation"]["total"], 0);
    }

    #[tokio::test]
    async fn test_list_models_advertises_published_aliases_only() {
        // The discoverability half of #2839: an alias you can send is useless
        // if nothing tells you it exists. `rerank-fast` is catalog-declared and
        // listed; `code` resolves identically but is an internal routing
        // default, so it must not appear.
        let mut aliases = HashMap::new();
        aliases.insert("rerank-fast".to_string(), "BAAI/bge-m3".to_string());
        aliases.insert("code".to_string(), "BAAI/bge-m3".to_string());
        let (app, state, _bundles_dir, _models_dir) =
            build_router_with_aliases(aliases, vec!["rerank-fast"]).await;
        seed_model(&state, "BAAI/bge-m3");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        let body = body_json(response).await;
        let models = body["models"].as_array().unwrap();
        assert_eq!(models[0]["aliases"], serde_json::json!(["rerank-fast"]));
    }

    #[tokio::test]
    async fn test_list_models_lists_bundle_and_profile_targets_on_their_model() {
        // A request through `bf16-sql` or `fast-bge` reaches `BAAI/bge-m3`, so
        // the listing names both aliases on that model.
        let mut aliases = HashMap::new();
        aliases.insert("bf16-sql".to_string(), "default:/BAAI/bge-m3".to_string());
        aliases.insert("fast-bge".to_string(), "baai/BGE-M3".to_string());
        let (app, state, _bundles_dir, _models_dir) =
            build_router_with_aliases(aliases, vec!["bf16-sql", "fast-bge"]).await;
        seed_model(&state, "BAAI/bge-m3");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        let body = body_json(response).await;
        let models = body["models"].as_array().unwrap();
        assert_eq!(
            models[0]["aliases"],
            serde_json::json!(["bf16-sql", "fast-bge"])
        );
    }

    #[tokio::test]
    async fn test_list_models_emits_an_empty_alias_list_not_a_missing_key() {
        // A consumer must be able to tell "this model has no aliases" from
        // "this gateway predates the field". Absence cannot carry that.
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_model(&state, "BAAI/bge-m3");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        let body = body_json(response).await;
        let models = body["models"].as_array().unwrap();
        assert_eq!(models[0]["aliases"], serde_json::json!([]));
    }

    #[tokio::test]
    async fn test_list_models_groups_and_sorts_multiple_aliases_per_model() {
        // One model can carry several names — `fastino/gliner2-large-v1` is
        // both knowledge-graph-best and named-entities-best in the live
        // catalog. Order is sorted so the payload is deterministic.
        let mut aliases = HashMap::new();
        aliases.insert("named-entities-best".to_string(), "BAAI/bge-m3".to_string());
        aliases.insert(
            "knowledge-graph-best".to_string(),
            "BAAI/bge-m3".to_string(),
        );
        let (app, state, _bundles_dir, _models_dir) =
            build_router_with_aliases(aliases, vec!["named-entities-best", "knowledge-graph-best"])
                .await;
        seed_model(&state, "BAAI/bge-m3");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        let body = body_json(response).await;
        let models = body["models"].as_array().unwrap();
        assert_eq!(
            models[0]["aliases"],
            serde_json::json!(["knowledge-graph-best", "named-entities-best"])
        );
    }

    #[tokio::test]
    async fn test_an_alias_to_an_unlisted_model_is_never_emitted() {
        // The existence-oracle guard. An alias whose target is not in this
        // caller's listing has no entry to attach to, so it cannot leak that
        // the target exists. Structural, not a filter that could be forgotten.
        let mut aliases = HashMap::new();
        aliases.insert("secret-best".to_string(), "org-9/private".to_string());
        let (app, state, _bundles_dir, _models_dir) =
            build_router_with_aliases(aliases, vec!["secret-best"]).await;
        seed_model(&state, "BAAI/bge-m3");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        let body = serde_json::to_string(&body_json(response).await).unwrap();
        assert!(!body.contains("secret-best"));
        assert!(!body.contains("org-9/private"));
    }

    #[tokio::test]
    async fn test_model_detail_carries_the_same_aliases() {
        let mut aliases = HashMap::new();
        aliases.insert("rerank-fast".to_string(), "BAAI/bge-m3".to_string());
        aliases.insert("code".to_string(), "BAAI/bge-m3".to_string());
        let (app, state, _bundles_dir, _models_dir) =
            build_router_with_aliases(aliases, vec!["rerank-fast"]).await;
        seed_model(&state, "BAAI/bge-m3");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models/BAAI%2Fbge-m3")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        assert_eq!(body["aliases"], serde_json::json!(["rerank-fast"]));
    }

    #[tokio::test]
    async fn test_list_models_emits_openai_list_shape() {
        // OpenAI-compat: `/v1/models` must carry the OpenAI list shape
        // (`object: "list"` + `data: [{id, object, created, owned_by}]`)
        // alongside the native `models` array so vanilla OpenAI clients
        // (and Open WebUI) can discover models without an external shim.
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_model(&state, "BAAI/bge-m3");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        assert_eq!(body["object"], "list");
        let data = body["data"].as_array().unwrap();
        assert_eq!(data.len(), 1);
        // `id` must equal the string `/v1/chat/completions` accepts.
        assert_eq!(data[0]["id"], "BAAI/bge-m3");
        assert_eq!(data[0]["object"], "model");
        assert_eq!(data[0]["owned_by"], "sie");
        assert!(data[0]["created"].is_i64());
        // Native shape still present (SDK consumers depend on it).
        assert_eq!(body["models"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_list_models_advertises_profile_variants() {
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_candle_variant_model(&state, "acme/embed");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;

        let native_ids: BTreeSet<&str> = body["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| model["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            native_ids,
            BTreeSet::from(["acme/embed", "acme/embed:candle"])
        );

        let openai_ids: BTreeSet<&str> = body["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| model["id"].as_str().unwrap())
            .collect();
        assert_eq!(
            openai_ids,
            BTreeSet::from(["acme/embed", "acme/embed:candle"])
        );
    }

    #[tokio::test]
    async fn test_list_models_advertises_profile_only_candle_variants() {
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_profile_only_candle_model(&state, "acme/candle-only");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;

        let native_ids: BTreeSet<&str> = body["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| model["name"].as_str().unwrap())
            .collect();
        assert_eq!(native_ids, BTreeSet::from(["acme/candle-only:candle"]));

        let openai_ids: BTreeSet<&str> = body["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| model["id"].as_str().unwrap())
            .collect();
        assert_eq!(openai_ids, BTreeSet::from(["acme/candle-only:candle"]));
    }

    #[tokio::test]
    async fn test_list_models_includes_registry_and_worker_only_models() {
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_model(&state, "BAAI/bge-m3");
        state
            .registry
            .update_worker(
                "http://worker-1:8080",
                worker_msg("worker-1", vec!["worker/only".to_string()]),
            )
            .await;

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        let models = body["models"].as_array().unwrap();
        assert_eq!(models.len(), 2);

        let by_name: HashMap<_, _> = models
            .iter()
            .map(|model| (model["name"].as_str().unwrap(), model))
            .collect();
        assert_eq!(by_name["BAAI/bge-m3"]["loaded"], false);
        assert_eq!(by_name["worker/only"]["loaded"], true);
        assert!(by_name["worker/only"]["inputs"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(by_name["worker/only"]["outputs"]
            .as_array()
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn test_list_models_canonicalizes_worker_model_names() {
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_model(&state, "BAAI/bge-m3");
        state
            .registry
            .update_worker(
                "http://worker-1:8080",
                worker_msg("worker-1", vec!["baai/BGE-M3".to_string()]),
            )
            .await;

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        let models = body["models"].as_array().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["name"], "BAAI/bge-m3");
        assert_eq!(models[0]["loaded"], true);
        assert_eq!(models[0]["state"], "loaded");
    }

    #[tokio::test]
    async fn test_get_model_detail_known_model_no_workers() {
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_model(&state, "BAAI/bge-m3");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models/BAAI/bge-m3")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        assert_eq!(body["name"], "BAAI/bge-m3");
        assert_eq!(body["loaded"], false);
        assert_eq!(body["state"], "available");
        assert!(!body["inputs"].as_array().unwrap().is_empty());
        assert!(body["profiles"].is_object());
        // Additive OpenAI retrieve-model fields are merged in.
        assert_eq!(body["id"], "BAAI/bge-m3");
        assert_eq!(body["object"], "model");
        assert_eq!(body["owned_by"], "sie");
        assert!(body["created"].is_i64());
        assert_eq!(body["pending_generation"]["total"], 0);
    }

    #[tokio::test]
    async fn test_get_model_detail_with_live_worker_reports_loaded() {
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_model(&state, "BAAI/bge-m3");
        state
            .registry
            .update_worker(
                "http://worker-1:8080",
                worker_msg("worker-1", vec!["BAAI/bge-m3".to_string()]),
            )
            .await;

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models/BAAI/bge-m3")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        assert_eq!(body["name"], "BAAI/bge-m3");
        assert_eq!(body["loaded"], true);
        assert_eq!(body["state"], "loaded");
    }

    #[tokio::test]
    async fn test_get_model_detail_canonicalizes_worker_model_names() {
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_model(&state, "BAAI/bge-m3");
        state
            .registry
            .update_worker(
                "http://worker-1:8080",
                worker_msg("worker-1", vec!["baai/BGE-M3".to_string()]),
            )
            .await;

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models/baai/bge-m3")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        assert_eq!(body["name"], "BAAI/bge-m3");
        assert_eq!(body["loaded"], true);
        assert_eq!(body["state"], "loaded");
    }

    #[tokio::test]
    async fn test_get_model_detail_unknown_returns_404() {
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_model(&state, "BAAI/bge-m3");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models/does/not/exist")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let body = body_json(response).await;
        assert_eq!(body["error"]["code"], "MODEL_NOT_FOUND");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("does/not/exist"));
    }

    #[tokio::test]
    async fn test_models_response_advertises_per_profile_lora_breakdown() {
        // M10: ``/v1/models`` must surface BOTH the model-level
        // ``lora_adapters`` union (back-compat for existing clients
        // listing advertised adapters) AND the per-profile
        // ``profile_lora_adapters`` breakdown so consumers needing
        // precise routing scope don't have to reverse-engineer it. A
        // model with disjoint adapter sets on ``default`` and ``a100``
        // must expose the union of all four under
        // ``capabilities.lora_adapters`` and the precise per-profile
        // mapping under ``capabilities.profile_lora_adapters``.
        let (app, state, _bundles_dir, _models_dir) = build_router_with_state().await;
        seed_multi_profile_lora_model(&state, "acme/multi");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models/acme/multi")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        let caps = body["capabilities"]
            .as_object()
            .expect("capabilities block");
        // Union (back-compat) carries every adapter advertised by any
        // profile.
        let mut union: Vec<String> = caps["lora_adapters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        union.sort();
        assert_eq!(
            union,
            vec!["a1".to_string(), "a2".to_string(), "b1".to_string()]
        );
        // Per-profile breakdown scopes adapters by profile name.
        let per_profile = caps["profile_lora_adapters"]
            .as_object()
            .expect("profile_lora_adapters present");
        let mut default_adapters: Vec<String> = per_profile["default"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        default_adapters.sort();
        assert_eq!(default_adapters, vec!["a1".to_string(), "a2".to_string()]);
        let a100_adapters: Vec<String> = per_profile["a100"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(a100_adapters, vec!["b1".to_string()]);
    }

    #[tokio::test]
    async fn test_get_model_detail_unknown_when_registry_empty_returns_404() {
        let (app, _state, _bundles_dir, _models_dir) = build_router_with_state().await;

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models/anything")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let body = body_json(response).await;
        assert_eq!(body["error"]["code"], "MODEL_NOT_FOUND");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("anything"));
    }

    fn seed_remote_backed_model(state: &AppState, bundles_dir: &std::path::Path, model_id: &str) {
        std::fs::write(
            bundles_dir.join("remote.yaml"),
            "name: remote\npriority: 1\nadapters:\n  - sie_server.adapters.remote.sie\n",
        )
        .unwrap();
        state.model_registry.reload();
        let mut profiles = HashMap::new();
        profiles.insert(
            "default".to_string(),
            ProfileConfig {
                kv_budget_tokens: None,
                max_output_tokens: None,
                grammar_profile: None,
                chat_template_kwargs: None,
                reasoning_effort: None,
                adapter_path: Some("sie_server.adapters.remote.sie:SieUpstreamAdapter".to_string()),
                max_batch_tokens: Some(8192),
                compute_precision: None,
                adapter_options: Some(serde_json::json!({
                    "loadtime": {"upstream": "team-sie", "upstream_model": "org/name"}
                })),
                extends: None,
            },
        );
        state
            .model_registry
            .add_model_config(ModelConfig {
                name: model_id.to_string(),
                hf_revision: None,
                description: None,
                release_date: None,
                routing: None,
                adapter_module: None,
                default_bundle: None,
                pool: None,
                profiles,
                inputs: None,
                tasks: None,
                max_sequence_length: None,
            })
            .unwrap();
    }

    #[tokio::test]
    async fn test_models_report_routing_on_every_entry() {
        let (app, state, bundles_dir, _models_dir) = build_router_with_state().await;
        seed_remote_backed_model(&state, bundles_dir.path(), "acme/remote");
        seed_model(&state, "BAAI/bge-m3");

        let listing = body_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .uri("/v1/models")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        let routing: HashMap<String, serde_json::Value> = listing["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| {
                (
                    model["name"].as_str().unwrap().to_string(),
                    model["routing"].clone(),
                )
            })
            .collect();
        assert_eq!(
            routing,
            HashMap::from([
                (
                    "acme/remote".to_string(),
                    serde_json::json!({"policy": "remote_only", "upstream_kind": "sie"})
                ),
                (
                    "BAAI/bge-m3".to_string(),
                    serde_json::json!({"policy": null, "upstream_kind": null})
                ),
            ])
        );

        let detail = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models/acme/remote")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(detail.status(), StatusCode::OK);
        assert_eq!(
            body_json(detail).await["routing"],
            serde_json::json!({"policy": "remote_only", "upstream_kind": "sie"})
        );
    }
}
