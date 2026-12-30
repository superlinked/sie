use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

/// OpenAI's ``reasoning_effort`` values in rising order, the only ones a
/// request or a model declaration may name.
pub const REASONING_EFFORT_VALUES: &[&str] =
    &["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// Refusal text for a ``reasoning_effort`` that is not one of OpenAI's values.
pub fn reasoning_effort_malformed_message() -> String {
    format!(
        "'reasoning_effort' must be one of: {}",
        REASONING_EFFORT_VALUES.join(", ")
    )
}

/// The ``reasoning_effort`` values a route accepts, read from the model YAML
/// (``tasks.generate.reasoning_effort`` or ``profiles.<p>.reasoning_effort``).
/// The worker resolves what each value does; the gateway only checks that the
/// route accepts it and reports the set on ``/v1/models``.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReasoningEffortDecl {
    /// Accepted values in OpenAI's order.
    pub accepted: Vec<String>,
    /// The value the route runs at when a request names none.
    pub default: Option<String>,
    /// The value a grammar-constrained request runs at when it names none.
    pub grammar: Option<String>,
}

impl ReasoningEffortDecl {
    fn from_yaml(value: &Value) -> Option<Self> {
        let declaration = value.as_object()?;
        let values = declaration.get("values")?.as_object()?;
        let accepted: Vec<String> = REASONING_EFFORT_VALUES
            .iter()
            .filter(|candidate| values.contains_key(**candidate))
            .map(|candidate| (*candidate).to_string())
            .collect();
        if accepted.is_empty() {
            return None;
        }
        let declared = |key: &str| {
            declaration
                .get(key)
                .and_then(Value::as_str)
                .filter(|named| accepted.iter().any(|value| value == named))
                .map(str::to_owned)
        };
        let default = declared("default");
        let grammar = declared("grammar");
        Some(Self {
            accepted,
            default,
            grammar,
        })
    }

    /// The YAML shape that parses back to this declaration. The gateway keeps
    /// only the accepted values, the default and the grammar value, so each
    /// value's own settings are left empty.
    pub fn to_yaml_value(&self) -> Value {
        let values: Map<String, Value> = self
            .accepted
            .iter()
            .map(|value| (value.clone(), json!({})))
            .collect();
        json!({"default": self.default, "grammar": self.grammar, "values": values})
    }
}

/// The operations a model YAML can declare under ``tasks``.
pub const MODEL_OPERATIONS: [&str; 4] = ["encode", "score", "extract", "generate"];

/// Fields mirrored from model YAML for ``/v1/models`` wire parity with
/// ``sie_server`` ``ModelInfo`` (inputs, outputs, dims, profiles, …).
#[derive(Debug, Clone, Default)]
pub struct ModelInfoExtras {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    /// The operations (``encode``, ``score``, ``extract``, ``generate``) the
    /// model YAML declares under ``tasks``, in that order. A task counts when
    /// its key is present with a non-null value, the rule the worker applies.
    /// ``None`` when the YAML declares none: ``outputs`` then holds a
    /// synthesized ``"dense"`` default, so it says nothing reliable about
    /// which operations the model serves.
    pub declared_tasks: Option<Vec<String>>,
    pub dims: HashMap<String, i64>,
    pub max_sequence_length: Option<u64>,
    /// Immutable Hugging Face commit SHA for the model weights. This is part
    /// of worker/gateway parity and is absent for unpinned or package-backed
    /// models.
    pub revision: Option<String>,
    /// One line about the model and the release date of its served weights
    /// (``YYYY-MM-DD``), from the model YAML. ``/v1/models`` reports both, ``""``
    /// when unset, because the System One model list (the TypeSafe SDKs) reads
    /// them as strings from every entry.
    pub description: Option<String>,
    pub release_date: Option<String>,
    /// Bare-model policy; explicit profile variants never apply it.
    pub routing: Option<RoutingConfig>,
    /// Per-request hard cap on ``max_new_tokens``. Mirrors
    /// ``tasks.generate.max_output_tokens`` from the model YAML; absent
    /// when the model has no ``generate`` task or the field was not
    /// set.
    pub max_output_tokens: Option<u32>,
    /// Per-profile overrides of ``tasks.generate.max_output_tokens``.
    /// Values are inheritance-resolved from ``profiles.<name>`` so request
    /// admission can use the concrete route's cap without widening the bare
    /// model or sibling variants.
    pub profile_max_output_tokens: HashMap<String, u32>,
    /// ``tasks.generate.context_length`` from the model YAML: the prompt plus
    /// completion envelope of the bare route.
    pub context_length: Option<u32>,
    /// Per-profile context windows. A materialized ``model:profile`` variant
    /// admits its resolved ``adapter_options.loadtime.max_seq_length`` as its
    /// context, as the worker's profile expansion does.
    pub profile_context_length: HashMap<String, u32>,
    /// ``tasks.generate.reasoning_effort`` from the model YAML.
    pub reasoning_effort: Option<ReasoningEffortDecl>,
    /// Per-profile ``reasoning_effort`` declarations: a profile's own, else
    /// its parent's. A profile without either uses the model-level one.
    pub profile_reasoning_effort: HashMap<String, ReasoningEffortDecl>,
    /// Nothing in the YAML lets the model reason: a generate task with no
    /// ``enable_thinking`` switch, reasoning parser, ``reasoning_effort``
    /// declaration or remote profile. Mirrors
    /// ``sie_server.config.model.ModelConfig.declares_no_reasoning``.
    pub declares_no_reasoning: bool,
    /// ``tasks.generate.capabilities.grammar`` from the
    /// model YAML — the list of grammar ``kind`` strings the model
    /// supports (e.g. ``["json_schema", "regex"]``). Gateway rejects
    /// requests whose ``grammar.kind`` is not in this list with 400
    /// ``unsupported_field``. ``None`` when the model has no
    /// ``generate`` task; empty ``Vec`` when grammar is explicitly
    /// disabled.
    pub grammar_capabilities: Option<Vec<String>>,
    /// Resolved ``tasks.generate.capabilities.streaming`` value. ``None``
    /// means the model has no generation task; a generation task with no
    /// explicit capability inherits the worker default of ``true``.
    pub streaming_supported: Option<bool>,
    /// Resolved ``tasks.generate.capabilities.chat`` value. ``None`` means
    /// the model has no generation task; a generation task with no explicit
    /// capability chats. A chat request to a model that declares ``false`` is
    /// refused before dispatch, because the worker could only refuse it after
    /// loading the model.
    pub chat_supported: Option<bool>,
    /// ``tasks.generate.grammar_profile`` from the model YAML — the name of a
    /// profile that grammar-constrained requests must be served on. When set,
    /// the chat/completions/generate handlers rewrite a grammar request's model
    /// id to the ``{model}:{grammar_profile}`` variant unless the requested
    /// profile declares its own grammar-safe sibling or a directly inheriting
    /// variant already preserves the resolved contract. ``None`` when the
    /// model has no ``generate`` task or does not declare the field.
    pub grammar_profile: Option<String>,
    /// Direct ``profiles.<name>.extends`` relationships. The gateway keeps
    /// these only to evaluate explicit variants that inherit the configured
    /// grammar-safe profile; they are not exposed by ``/v1/models``.
    pub profile_parents: HashMap<String, String>,
    /// ``tasks.generate.capabilities.tools`` from the model YAML — a
    /// single boolean advertising whether the model supports
    /// OpenAI-style tool calling. The chat completion handler gates
    /// requests carrying a ``tools`` array on this flag with a 400
    /// ``unsupported_field`` when the model declares ``false`` (or
    /// has no ``generate`` task). Defaults to ``false`` per
    /// :class:`sie_server.config.model.GenerateCapabilities`.
    pub tools_supported: Option<bool>,
    /// ``tasks.generate.capabilities.code`` from the model YAML — a
    /// boolean advertising whether the model is validated for code
    /// generation (backs the ``model="code"`` alias). Informational
    /// only; never request-gated. Defaults to ``false`` when the
    /// ``capabilities`` block or the key is absent.
    pub code: bool,
    /// ``tasks.generate.capabilities.sql`` from the model YAML — a
    /// boolean advertising whether the model targets the SQL path
    /// (backs the ``model="sql"`` alias). Informational only; never
    /// request-gated. Defaults to ``false`` when absent.
    pub sql: bool,
    /// ``tasks.generate.capabilities.guard`` from the model YAML — a
    /// boolean advertising whether the model is a content-moderation /
    /// policy-check guard (backs the ``model="guard"`` alias).
    /// Informational only; never request-gated. Defaults to ``false``
    /// when absent.
    pub guard: bool,
    /// Multi-LoRA served-names advertised on ``/v1/models`` under
    /// ``capabilities.lora_adapters``. Union of the public served-names across
    /// the model's profiles (``profiles.<p>.adapter_options.loadtime.lora_paths``
    /// keys). Only served-names are surfaced — never the source HF-ids/paths
    /// (avoids leaking a tenant's private adapter source). ``None`` when the
    /// model declares no adapters. Kept for back-compat as the model-level
    /// summary; per-profile precise scoping lives in ``profile_lora_adapters``.
    pub lora_adapters: Option<Vec<String>>,
    /// Per-profile breakdown of the served-names advertised in
    /// ``lora_adapters``. Each entry is ``profile_name → [adapter_name,
    /// ...]`` — the set of LoRA served-names actually configured for that
    /// profile (``profiles.<p>.adapter_options.loadtime.lora_paths`` keys).
    /// ``None`` when the model declares no adapters on any profile. Profiles
    /// that exist but declare zero adapters are omitted (the validation
    /// path treats a missing entry the same as "no adapters advertised
    /// here"). Validation MUST use this map — not ``lora_adapters`` — so a
    /// request for profile A cannot accept an adapter only configured for
    /// profile B. ``lora_adapters`` (the union) is derivable by flattening
    /// the values and deduping.
    pub profile_lora_adapters: Option<HashMap<String, Vec<String>>>,
}

/// Whether nothing in a raw model YAML lets the model reason. A remote
/// profile counts as able to reason, because SIE cannot know whether its
/// upstream does.
fn declares_no_reasoning(raw: &Value) -> bool {
    let Some(generate) = raw
        .get("tasks")
        .and_then(|tasks| tasks.get("generate"))
        .and_then(Value::as_object)
    else {
        return false;
    };
    if raw.get("remote_backed").and_then(Value::as_bool) == Some(true)
        || generate
            .get("reasoning_effort")
            .is_some_and(|value| !value.is_null())
        || generate
            .get("chat_template_kwargs")
            .and_then(|kwargs| kwargs.get("enable_thinking"))
            .is_some()
    {
        return false;
    }
    let Some(profiles) = raw.get("profiles").and_then(Value::as_object) else {
        return true;
    };
    profiles.values().all(|profile| {
        let adapter_path = profile
            .get("adapter_path")
            .and_then(Value::as_str)
            .or_else(|| {
                profile
                    .get("extends")
                    .and_then(Value::as_str)
                    .and_then(|parent| profiles.get(parent))
                    .and_then(|parent| parent.get("adapter_path"))
                    .and_then(Value::as_str)
            });
        !adapter_path.is_some_and(|path| path.starts_with(REMOTE_ADAPTER_MODULE_PREFIX))
            && profile.get("reasoning_effort").is_none_or(Value::is_null)
            && profile
                .get("chat_template_kwargs")
                .and_then(|kwargs| kwargs.get("enable_thinking"))
                .is_none()
            && profile
                .get("adapter_options")
                .and_then(|options| options.get("loadtime"))
                .and_then(|loadtime| loadtime.get("reasoning_parser"))
                .is_none_or(Value::is_null)
    })
}

impl ModelInfoExtras {
    /// Best-effort extraction from a raw model YAML document (same files as
    /// ``sie_server`` / ``sie-config``). Missing sections fall back to
    /// conservative defaults so the JSON shape stays valid.
    pub fn from_yaml_raw(raw: &serde_json::Value) -> Self {
        let mut extras = Self::default();

        if let serde_json::Value::Object(m) = raw.get("inputs").unwrap_or(&serde_json::Value::Null)
        {
            for (k, v) in m {
                let ks = k.as_str();
                if matches!(v, serde_json::Value::Bool(true)) {
                    extras.inputs.push(ks.to_string());
                }
            }
        }
        if extras.inputs.is_empty() {
            extras.inputs.push("text".to_string());
        }

        extras.max_sequence_length = raw.get("max_sequence_length").and_then(|v| v.as_u64());
        extras.revision = raw
            .get("hf_revision")
            .and_then(|value| value.as_str())
            .filter(|value| !value.is_empty())
            .map(str::to_owned);

        extras.description = raw
            .get("description")
            .and_then(|value| value.as_str())
            .map(str::to_owned);
        extras.release_date = raw
            .get("release_date")
            .and_then(|value| value.as_str())
            .map(str::to_owned);

        extras.routing = raw
            .get("routing")
            .and_then(|value| serde_json::from_value(value.clone()).ok());

        let tasks = raw.get("tasks");
        if let Some(enc) = tasks.and_then(|t| match t.get("encode")? {
            serde_json::Value::Object(m) => Some(m),
            _ => None,
        }) {
            for (k, v) in enc {
                let key = k.as_str();
                if key.is_empty() {
                    continue;
                }
                match v {
                    serde_json::Value::Object(vm) => {
                        if let Some(dim) = vm.get("dim").and_then(|d| {
                            d.as_u64().or_else(|| d.as_i64().map(|i| i.max(0) as u64))
                        }) {
                            extras.dims.insert(key.to_string(), dim as i64);
                            extras.outputs.push(key.to_string());
                        } else if !vm.is_empty() {
                            extras.outputs.push(key.to_string());
                        }
                    }
                    serde_json::Value::Null => {}
                    _ => {
                        extras.outputs.push(key.to_string());
                    }
                }
            }
        }

        // Non-encode tasks contribute output kinds too, mirroring
        // ``ModelConfig.outputs`` in ``packages/sie_server/src/sie_server/config/model.py``.
        if let Some(t) = tasks {
            if matches!(t.get("score"), Some(serde_json::Value::Object(_))) {
                extras.outputs.push("score".to_string());
            }
            if matches!(t.get("extract"), Some(serde_json::Value::Object(_))) {
                extras.outputs.push("json".to_string());
            }
            if let Some(serde_json::Value::Object(gen)) = t.get("generate") {
                extras.outputs.push("tokens".to_string());
                // Surface the per-request cap so
                // ``proxy_chat`` can reject overflowing
                // ``max_completion_tokens`` requests pre-publish.
                if let Some(cap) = gen
                    .get("max_output_tokens")
                    .and_then(|v| v.as_u64())
                    .and_then(|n| u32::try_from(n).ok())
                {
                    extras.max_output_tokens = Some(cap);
                }
                extras.context_length = gen
                    .get("context_length")
                    .and_then(Value::as_u64)
                    .and_then(|n| u32::try_from(n).ok());
                extras.reasoning_effort = gen
                    .get("reasoning_effort")
                    .and_then(ReasoningEffortDecl::from_yaml);
                // Read the per-model grammar capability list.
                // The YAML shape is
                // ``tasks.generate.capabilities.grammar: [kind, ...]``;
                // missing => default to an empty list so the gateway
                // explicitly rejects grammar requests rather than
                // silently passing them through. A missing
                // ``generate`` task leaves ``grammar_capabilities ==
                // None`` so non-generation endpoints don't fail the
                // gate.
                let capabilities = gen.get("capabilities").and_then(|c| match c {
                    serde_json::Value::Object(m) => Some(m),
                    _ => None,
                });
                let grammar = capabilities
                    .and_then(|m| m.get("grammar"))
                    .and_then(|g| match g {
                        serde_json::Value::Array(seq) => Some(
                            seq.iter()
                                .filter_map(|v| v.as_str().map(String::from))
                                .collect::<Vec<String>>(),
                        ),
                        _ => None,
                    })
                    .unwrap_or_default();
                extras.grammar_capabilities = Some(grammar);
                extras.streaming_supported = Some(
                    capabilities
                        .and_then(|m| m.get("streaming"))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true),
                );
                extras.chat_supported = Some(
                    capabilities
                        .and_then(|m| m.get("chat"))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true),
                );
                // ``tasks.generate.grammar_profile: <name>`` — optional profile
                // that grammar requests are routed to (the gateway rewrites the
                // model id to ``{model}:{name}``). Absent => no rewrite.
                extras.grammar_profile = gen
                    .get("grammar_profile")
                    .and_then(|v| v.as_str())
                    .map(String::from);
                // ``capabilities.tools: bool`` defaults to ``false``
                // — mirrors :class:`GenerateCapabilities` in the
                // worker config. Absent ``capabilities`` block also
                // resolves to ``false``.
                let tools = capabilities
                    .and_then(|m| m.get("tools"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                extras.tools_supported = Some(tools);
                // ``capabilities.{code,sql,guard}: bool`` — informational
                // job-capability flags that back the ``model="code"`` /
                // ``"sql"`` / ``"guard"`` aliases. Each defaults to
                // ``false`` when the ``capabilities`` block or the key is
                // absent (mirrors :class:`GenerateCapabilities`).
                extras.code = capabilities
                    .and_then(|m| m.get("code"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                extras.sql = capabilities
                    .and_then(|m| m.get("sql"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                extras.guard = capabilities
                    .and_then(|m| m.get("guard"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
            }
        }

        if let Some(serde_json::Value::Object(profiles)) = raw.get("profiles") {
            for (profile_name, profile) in profiles {
                let Some(parent_name) = profile.get("extends").and_then(serde_json::Value::as_str)
                else {
                    continue;
                };
                extras
                    .profile_parents
                    .insert(profile_name.to_string(), parent_name.to_string());
            }

            fn resolve_profile_output_cap(
                profiles: &serde_json::Map<String, serde_json::Value>,
                profile_name: &str,
                seen: &mut HashSet<String>,
            ) -> Option<u32> {
                if !seen.insert(profile_name.to_string()) {
                    return None;
                }
                let profile = profiles.get(profile_name)?.as_object()?;
                if let Some(cap) = profile
                    .get("max_output_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .filter(|value| *value > 0)
                    .and_then(|value| u32::try_from(value).ok())
                {
                    return Some(cap);
                }
                let parent = profile.get("extends").and_then(serde_json::Value::as_str)?;
                resolve_profile_output_cap(profiles, parent, seen)
            }

            for profile_name in profiles.keys() {
                if let Some(cap) =
                    resolve_profile_output_cap(profiles, profile_name, &mut HashSet::new())
                {
                    extras
                        .profile_max_output_tokens
                        .insert(profile_name.to_string(), cap);
                }
            }

            let parent_of = |profile: &Value| -> Option<&Value> {
                profiles.get(profile.get("extends").and_then(Value::as_str)?)
            };
            for (profile_name, profile) in profiles {
                if let Some(declaration) = profile
                    .get("reasoning_effort")
                    .or_else(|| {
                        parent_of(profile).and_then(|parent| parent.get("reasoning_effort"))
                    })
                    .and_then(ReasoningEffortDecl::from_yaml)
                {
                    extras
                        .profile_reasoning_effort
                        .insert(profile_name.to_string(), declaration);
                }
                let own_loadtime = profile
                    .get("adapter_options")
                    .and_then(|options| options.get("loadtime"))
                    .and_then(Value::as_object)
                    .filter(|loadtime| !loadtime.is_empty());
                let loadtime = own_loadtime.or_else(|| {
                    parent_of(profile)
                        .and_then(|parent| parent.get("adapter_options"))
                        .and_then(|options| options.get("loadtime"))
                        .and_then(Value::as_object)
                });
                if let Some(window) = loadtime
                    .and_then(|loadtime| loadtime.get("max_seq_length"))
                    .and_then(Value::as_u64)
                    .filter(|value| *value > 0)
                    .and_then(|value| u32::try_from(value).ok())
                {
                    extras
                        .profile_context_length
                        .insert(profile_name.to_string(), window);
                }
            }
        }
        extras.declares_no_reasoning = declares_no_reasoning(raw);

        // Multi-LoRA: collect the served-names declared per profile and
        // also flatten/dedup them into the model-level union. The
        // per-profile map is the precise capability the gateway gates
        // against; the union is preserved for back-compat on /v1/models.
        // Only the public served-names are advertised — never the source
        // HF-ids/paths.
        if let Some(serde_json::Value::Object(profiles)) = raw.get("profiles") {
            let mut per_profile: HashMap<String, Vec<String>> = HashMap::new();
            let mut union_names: Vec<String> = Vec::new();
            for (pname, pcfg) in profiles {
                let profile_name = pname.as_str();
                let lora_paths = pcfg
                    .get("adapter_options")
                    .and_then(|a| a.get("loadtime"))
                    .and_then(|l| l.get("lora_paths"));
                let mut profile_names: Vec<String> = Vec::new();
                if let Some(serde_json::Value::Object(m)) = lora_paths {
                    for k in m.keys() {
                        if !profile_names.contains(k) {
                            profile_names.push(k.clone());
                        }
                        if !union_names.contains(k) {
                            union_names.push(k.clone());
                        }
                    }
                }
                if !profile_names.is_empty() {
                    per_profile.insert(profile_name.to_string(), profile_names);
                }
            }
            if !union_names.is_empty() {
                extras.lora_adapters = Some(union_names);
            }
            if !per_profile.is_empty() {
                extras.profile_lora_adapters = Some(per_profile);
            }
        }

        let tasks_absent_or_empty = match tasks {
            None | Some(serde_json::Value::Null) => true,
            Some(serde_json::Value::Object(m)) => m.is_empty(),
            _ => false,
        };
        if extras.outputs.is_empty() && tasks_absent_or_empty {
            extras.outputs.push("dense".to_string());
        }
        extras.declared_tasks = tasks.and_then(Value::as_object).and_then(|declared| {
            let operations: Vec<String> = MODEL_OPERATIONS
                .iter()
                .filter(|operation| declared.get(**operation).is_some_and(|v| !v.is_null()))
                .map(|operation| (*operation).to_string())
                .collect();
            (!operations.is_empty()).then_some(operations)
        });

        extras
    }

    pub fn from_model_config(config: &ModelConfig) -> Self {
        let mut extras = match serde_json::to_value(config) {
            Ok(v) => Self::from_yaml_raw(&v),
            Err(_) => Self {
                inputs: vec!["text".to_string()],
                outputs: vec!["dense".to_string()],
                declared_tasks: None,
                dims: HashMap::new(),
                max_sequence_length: config.max_sequence_length,
                revision: None,
                description: config.description.clone(),
                release_date: config.release_date.clone(),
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
        };
        // Preserve even programmatically constructed policy for registry
        // validation; a failed best-effort YAML decode must not erase it.
        extras.routing = config.routing.clone();
        extras
    }

    /// Whether the model can serve vision *generation* on
    /// ``/v1/chat/completions``: it must accept image input AND declare a
    /// generation task. ``inputs.image`` alone is also set by encode-only
    /// image models (CLIP/SigLIP), which must not accept a chat image
    /// request; ``outputs`` carries ``"tokens"`` only when a ``generate``
    /// task is present (see ``from_yaml_raw``).
    pub fn supports_vision_generation(&self) -> bool {
        self.inputs.iter().any(|s| s == "image") && self.outputs.iter().any(|s| s == "tokens")
    }

    /// Whether the model can serve video *generation* on
    /// ``/v1/chat/completions``: ``inputs.video`` AND a generation task
    /// (``inputs.video`` alone is also set by video encode models).
    pub fn supports_video_generation(&self) -> bool {
        self.inputs.iter().any(|s| s == "video") && self.outputs.iter().any(|s| s == "tokens")
    }
}

/// Bare-model policy, carrying no endpoint, credential or admission evidence.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(try_from = "RoutingFields")]
pub struct RoutingConfig {
    pub policy: RoutingPolicy,
    pub fallback_profile: Option<String>,
    pub triggers: Option<Vec<FallbackTrigger>>,
    pub wake_above: Option<f64>,
    pub sleep_below: Option<f64>,
    pub window_s: Option<f64>,
    pub cooldown_s: Option<f64>,
}

/// The worker's model_dump includes null unused fields; accept those while
/// refusing non-null fields belonging to another policy and unknown fields.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RoutingFields {
    policy: RoutingPolicy,
    #[serde(default)]
    fallback_profile: Option<String>,
    #[serde(default)]
    triggers: Option<Vec<FallbackTrigger>>,
    #[serde(default)]
    wake_above: Option<f64>,
    #[serde(default)]
    sleep_below: Option<f64>,
    #[serde(default)]
    window_s: Option<f64>,
    #[serde(default)]
    cooldown_s: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingPolicy {
    RemoteOnly,
    Fallback,
    Threshold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackTrigger {
    Provisioning,
    ModelLoading,
    Saturated,
    Unhealthy,
}

impl FallbackTrigger {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Provisioning => "provisioning",
            Self::ModelLoading => "model_loading",
            Self::Saturated => "saturated",
            Self::Unhealthy => "unhealthy",
        }
    }
}

impl TryFrom<RoutingFields> for RoutingConfig {
    type Error = String;
    fn try_from(fields: RoutingFields) -> Result<Self, Self::Error> {
        let routing = Self {
            policy: fields.policy,
            fallback_profile: fields.fallback_profile,
            triggers: fields.triggers,
            wake_above: fields.wake_above,
            sleep_below: fields.sleep_below,
            window_s: fields.window_s,
            cooldown_s: fields.cooldown_s,
        };
        routing.validate()?;
        Ok(routing)
    }
}

impl RoutingConfig {
    pub fn policy_name(&self) -> &'static str {
        match self.policy {
            RoutingPolicy::RemoteOnly => "remote_only",
            RoutingPolicy::Fallback => "fallback",
            RoutingPolicy::Threshold => "threshold",
        }
    }

    pub fn fallback_profile(&self) -> Option<&str> {
        self.fallback_profile.as_deref()
    }

    pub fn permits(&self, trigger: FallbackTrigger) -> bool {
        matches!(
            self.policy,
            RoutingPolicy::Fallback | RoutingPolicy::Threshold
        ) && self.triggers.as_ref().map_or(
            matches!(
                trigger,
                FallbackTrigger::Provisioning | FallbackTrigger::ModelLoading
            ),
            |triggers| triggers.contains(&trigger),
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        let bounds = [
            self.wake_above,
            self.sleep_below,
            self.window_s,
            self.cooldown_s,
        ];
        if bounds
            .iter()
            .flatten()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err("routing threshold bounds must be finite and positive".into());
        }
        if [self.window_s, self.cooldown_s]
            .iter()
            .flatten()
            .any(|value| *value > 86400.0)
        {
            return Err("threshold windows must not exceed 86400 seconds".into());
        }
        match self.policy {
            RoutingPolicy::RemoteOnly => {
                if self.fallback_profile.is_some()
                    || self.triggers.is_some()
                    || bounds.iter().any(Option::is_some)
                {
                    return Err("remote_only routing takes no other field".into());
                }
            }
            RoutingPolicy::Fallback | RoutingPolicy::Threshold => {
                if self.fallback_profile.as_deref().is_none_or(str::is_empty) {
                    return Err("routing must name a nonempty fallback profile".into());
                }
                if self.policy == RoutingPolicy::Fallback {
                    if bounds.iter().any(Option::is_some) {
                        return Err("fallback routing takes no threshold bounds".into());
                    }
                    if self.triggers.as_ref().is_some_and(|triggers| {
                        triggers.is_empty()
                            || triggers.iter().collect::<HashSet<_>>().len() != triggers.len()
                    }) {
                        return Err("routing triggers must be nonempty and unique".into());
                    }
                } else if self.triggers.is_some()
                    || bounds.iter().any(Option::is_none)
                    || self.sleep_below >= self.wake_above
                {
                    return Err("threshold routing needs ordered bounds and no triggers".into());
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelConfig {
    #[serde(alias = "sie_id")]
    pub name: String,
    #[serde(default)]
    pub hf_revision: Option<String>,
    /// One line about the model, reported by ``/v1/models``.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Release date of the served weights (``YYYY-MM-DD``), reported by ``/v1/models``.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_date: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<RoutingConfig>,
    #[serde(default)]
    pub adapter_module: Option<String>,
    #[serde(default)]
    pub default_bundle: Option<String>,
    #[serde(default)]
    pub pool: Option<String>,
    #[serde(default)]
    pub profiles: HashMap<String, ProfileConfig>,
    /// Model YAML ``inputs:`` map (e.g. ``text: true``).
    #[serde(default)]
    pub inputs: Option<HashMap<String, bool>>,
    #[serde(default)]
    pub max_sequence_length: Option<u64>,
    /// Full ``tasks:`` tree from YAML (encode outputs / dims).
    #[serde(default)]
    pub tasks: Option<serde_json::Value>,
}

impl ModelConfig {
    /// A model that declares only the given fields. Every other field is
    /// `None`, the same as a model YAML that omits it.
    ///
    /// `hf_revision` has no default because it identifies the weights, and
    /// `pool` has none because `None` assigns the model to the `default`
    /// pool. The registry refuses a model without profiles.
    ///
    /// A caller sets the rest with struct update syntax. One that copies a
    /// declared model must set each field the model declares: without
    /// `routing` it has no fallback, and without `max_sequence_length` or
    /// `tasks` the gateway does not know its limits or outputs.
    pub fn new(
        name: impl Into<String>,
        hf_revision: Option<String>,
        profiles: HashMap<String, ProfileConfig>,
        pool: Option<String>,
    ) -> Self {
        Self {
            name: name.into(),
            hf_revision,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool,
            profiles,
            inputs: None,
            max_sequence_length: None,
            tasks: None,
        }
    }
}

/// `Default` is a profile that declares nothing, the same as an empty
/// profile in a model YAML. It is not a valid profile: a caller must set
/// `adapter_path`, or `extends` to inherit one, and the registry refuses a
/// profile with neither. Every other `None` means undeclared, so a caller
/// that copies a declared profile must set each field the profile declares.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ProfileConfig {
    #[serde(default)]
    pub kv_budget_tokens: Option<u32>,
    #[serde(default)]
    pub adapter_path: Option<String>,
    #[serde(default)]
    pub max_batch_tokens: Option<u32>,
    #[serde(default)]
    pub compute_precision: Option<String>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    /// Optional profile-scoped grammar fallback. This lets a concrete
    /// long-context or thinking route name a non-speculative sibling that
    /// preserves its launch shape instead of using the model-wide fallback.
    #[serde(default)]
    pub grammar_profile: Option<String>,
    /// Per-profile tokenizer/chat mode overrides. Grammar fallbacks must
    /// preserve these exactly so routing cannot switch thinking mode.
    #[serde(default)]
    pub chat_template_kwargs: Option<serde_json::Value>,
    /// Per-profile ``reasoning_effort`` declaration; see
    /// :struct:`ReasoningEffortDecl`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<serde_json::Value>,
    #[serde(default)]
    pub adapter_options: Option<serde_json::Value>,
    #[serde(default)]
    pub extends: Option<String>,
}

/// Module prefix of the adapters that forward a profile to an upstream.
pub(crate) const REMOTE_ADAPTER_MODULE_PREFIX: &str = "sie_server.adapters.remote.";

/// The upstream kind each remote adapter module calls. An adapter refuses an
/// upstream of any other kind when it loads, so the module determines the kind.
const REMOTE_ADAPTER_UPSTREAM_KINDS: &[(&str, &str)] = &[
    ("sie_server.adapters.remote.openai", "openai"),
    ("sie_server.adapters.remote.sie", "sie"),
];

pub(crate) fn remote_adapter_upstream_kind(module: &str) -> Option<&'static str> {
    REMOTE_ADAPTER_UPSTREAM_KINDS
        .iter()
        .find(|(candidate, _)| *candidate == module)
        .map(|(_, kind)| *kind)
}

/// The side that serves a route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServedBy {
    Local,
    /// A remote profile, with the upstream its load-time options name.
    Remote {
        upstream: Option<String>,
    },
}

#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub name: String,
    /// Canonical catalog model id shared by the bare route and every explicit
    /// profile variant. This remains available for profile-only catalogs where
    /// the bare route is intentionally absent from the registry snapshot.
    pub canonical_base_model: String,
    /// Canonical catalog profile represented by this route (`default` for the
    /// bare model, otherwise the explicit `base-model:profile` suffix).
    pub canonical_profile: String,
    pub pool: Option<String>,
    pub bundles: Vec<String>,
    pub adapter_modules: HashSet<String>,
    pub profile_names: HashSet<String>,
    pub profile_configs: HashMap<String, CanonicalProfile>,
    pub info_extras: ModelInfoExtras,
}

impl ModelEntry {
    /// An entry that no bundle serves, with no profiles and no model info.
    /// The arguments identify the route, so they have no defaults. A caller
    /// sets the rest with struct update syntax. An entry with `bundles` must
    /// also set `pool`, because `None` means the `default` pool.
    pub fn new(
        name: impl Into<String>,
        canonical_base_model: impl Into<String>,
        canonical_profile: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            canonical_base_model: canonical_base_model.into(),
            canonical_profile: canonical_profile.into(),
            pool: None,
            bundles: Vec::new(),
            adapter_modules: HashSet::new(),
            profile_names: HashSet::new(),
            profile_configs: HashMap::new(),
            info_extras: ModelInfoExtras::default(),
        }
    }

    /// Effective output-token cap for this concrete route. A profile override
    /// takes precedence only for that route; otherwise the model-level cap is
    /// retained as the worker-authoritative fallback.
    pub fn effective_max_output_tokens(&self) -> Option<u32> {
        self.info_extras
            .profile_max_output_tokens
            .get(&self.canonical_profile)
            .copied()
            .or(self.info_extras.max_output_tokens)
    }

    /// Prompt plus completion tokens this concrete route admits. An explicit
    /// profile variant admits its profile's window, the bare route the
    /// model-level context, as the worker's profile expansion materializes them.
    pub fn effective_context_length(&self) -> Option<u32> {
        if self.canonical_profile != "default" {
            if let Some(window) = self
                .info_extras
                .profile_context_length
                .get(&self.canonical_profile)
            {
                return Some(*window);
            }
        }
        self.info_extras.context_length
    }

    /// The ``reasoning_effort`` declaration that governs this concrete route.
    pub fn effective_reasoning_effort(&self) -> Option<&ReasoningEffortDecl> {
        self.info_extras
            .profile_reasoning_effort
            .get(&self.canonical_profile)
            .or(self.info_extras.reasoning_effort.as_ref())
    }

    /// The refusal text for ``value`` on this route, ``None`` when the route
    /// accepts it. ``none`` is accepted on a model that cannot reason at all.
    pub fn reasoning_effort_refusal(&self, value: &str, model_name: &str) -> Option<String> {
        match self.effective_reasoning_effort() {
            Some(declaration) if declaration.accepted.iter().any(|accepted| accepted == value) => {
                None
            }
            Some(declaration) => Some(format!(
                "Model '{model_name}' does not support reasoning_effort '{value}'. Supported values: {}",
                declaration.accepted.join(", ")
            )),
            None if value == "none" && self.info_extras.declares_no_reasoning => None,
            None => Some(format!(
                "Model '{model_name}' does not support reasoning_effort; send the request without it"
            )),
        }
    }

    /// ``capabilities.reasoning`` on ``/v1/models``: null for a model without a
    /// generate task or one that cannot reason.
    fn reasoning_capability_value(&self) -> Value {
        if self.info_extras.streaming_supported.is_none() || self.info_extras.declares_no_reasoning
        {
            return Value::Null;
        }
        let declaration = self.effective_reasoning_effort();
        json!({
            "effort": declaration.map(|declaration| declaration.accepted.clone()).unwrap_or_default(),
            "default_effort": declaration.and_then(|declaration| declaration.default.clone()),
            "grammar_effort": declaration.and_then(|declaration| declaration.grammar.clone()),
            "budget_tokens": {},
        })
    }

    /// JSON shaped like ``sie_server.api.models.ModelInfo`` for HTTP clients.
    pub fn to_model_info_value(&self, loaded: bool) -> Value {
        let state = if loaded { "loaded" } else { "available" };
        let mut profiles = Map::new();
        for pname in &self.profile_names {
            profiles.insert(pname.clone(), json!({ "is_default": pname == "default" }));
        }
        json!({
            "name": self.name,
            "inputs": self.info_extras.inputs,
            "outputs": self.info_extras.outputs,
            "dims": self.info_extras.dims,
            "loaded": loaded,
            "state": state,
            "last_error": Value::Null,
            "max_sequence_length": self.info_extras.max_sequence_length,
            "context_length": self.effective_context_length(),
            "max_output_tokens": self.effective_max_output_tokens(),
            "revision": self.info_extras.revision,
            "description": self.info_extras.description.as_deref().unwrap_or(""),
            "release_date": self.info_extras.release_date.as_deref().unwrap_or(""),
            "profiles": Value::Object(profiles),
            // Advertised model capabilities. ``lora_adapters`` lists the
            // public served-names of declared LoRA adapters (union across
            // profiles, never source paths; omitted when the model declares
            // none). ``profile_lora_adapters`` is the per-profile breakdown
            // — added by G-M10 so consumers needing precise routing scope
            // don't have to reverse-engineer it from the union. Both
            // fields are documented in the OpenAPI schema on
            // ``ModelCapabilitiesWire``.
            "capabilities": {
                "lora_adapters": self.info_extras.lora_adapters,
                "profile_lora_adapters": self.info_extras.profile_lora_adapters,
                "grammar": self.info_extras.grammar_capabilities,
                "streaming": self.info_extras.streaming_supported,
                "chat": self.info_extras.chat_supported,
                "tools": self.info_extras.tools_supported,
                "code": self.info_extras.code,
                "sql": self.info_extras.sql,
                "guard": self.info_extras.guard,
                "reasoning": self.reasoning_capability_value(),
            },
            "routing": self.routing_value(),
        })
    }

    /// Configured bare-model policy on ``/v1/models``; explicit variants carry
    /// no policy. Without a routing block, a remote default is ``remote_only``.
    /// The upstream kind is derived from the adapter, never an endpoint or key.
    fn routing_value(&self) -> Value {
        if let Some(routing) = &self.info_extras.routing {
            let profile_name = routing.fallback_profile().unwrap_or("default");
            let kind = self
                .profile_configs
                .get(profile_name)
                .and_then(|profile| profile.adapter_path.as_deref())
                .and_then(|path| {
                    remote_adapter_upstream_kind(path.split(':').next().unwrap_or(path))
                });
            return json!({ "policy": routing.policy_name(), "upstream_kind": kind });
        }
        match self.default_adapter_module() {
            Some(module) if module.starts_with(REMOTE_ADAPTER_MODULE_PREFIX) => json!({
                "policy": "remote_only",
                "upstream_kind": remote_adapter_upstream_kind(module),
            }),
            _ => Self::no_routing_value(),
        }
    }

    /// The routing of a model without a remote route.
    pub fn no_routing_value() -> Value {
        json!({ "policy": Value::Null, "upstream_kind": Value::Null })
    }

    /// The remote profile that this model's routing names, as its registry id
    /// and its profile name.
    pub fn routed_remote_profile(&self) -> Option<(String, &str)> {
        let profile = self.info_extras.routing.as_ref()?.fallback_profile()?;
        Some((
            format!("{}:{}", self.canonical_base_model, profile),
            profile,
        ))
    }

    /// The side that serves this route, by the single server's rule: a route
    /// whose default profile uses a remote adapter is served by the upstream
    /// that profile names.
    pub fn served_by(&self) -> ServedBy {
        match self.default_adapter_module() {
            Some(module) if module.starts_with(REMOTE_ADAPTER_MODULE_PREFIX) => ServedBy::Remote {
                upstream: self
                    .profile_configs
                    .get("default")
                    .and_then(|profile| profile.adapter_options.as_ref())
                    .and_then(|options| options.pointer("/loadtime/upstream"))
                    .and_then(Value::as_str)
                    .map(str::to_string),
            },
            _ => ServedBy::Local,
        }
    }

    fn default_adapter_module(&self) -> Option<&str> {
        self.profile_configs
            .get("default")
            .and_then(|profile| profile.adapter_path.as_deref())
            .map(|path| path.split(':').next().unwrap_or(path))
    }

    /// Per-profile LoRA-adapter served-names for this entry, scoped to a
    /// specific profile (not the union across profiles).
    ///
    /// Validation MUST go through here, not ``info_extras.lora_adapters``
    /// — the union accepts an adapter that's only configured for a
    /// *different* profile, so the gateway would pass through a request
    /// the worker then fails with an opaque "adapter not loaded" instead
    /// of a clean 400 ``unknown_lora_adapter``. Closes review finding
    /// M10.
    ///
    /// Returns:
    /// * ``Some(&Vec<String>)`` — the model advertises adapters for this
    ///   profile; validate the request against this list.
    /// * ``None`` — either the model declares no LoRA adapters at all, or
    ///   the given profile exists but has no adapters configured. In
    ///   either case the gate should reject any non-``None`` request
    ///   ``lora_adapter`` because nothing is advertised here.
    pub fn lora_adapters_for_profile(&self, profile_name: &str) -> Option<&Vec<String>> {
        self.info_extras
            .profile_lora_adapters
            .as_ref()
            .and_then(|m| m.get(profile_name))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalProfile {
    pub kv_budget_tokens: Option<u32>,
    pub adapter_path: Option<String>,
    pub max_batch_tokens: Option<u32>,
    pub compute_precision: Option<String>,
    pub max_output_tokens: Option<u32>,
    pub adapter_options: Option<serde_json::Value>,
    pub grammar_profile: Option<String>,
    pub chat_template_kwargs: Option<serde_json::Value>,
}

impl CanonicalProfile {
    pub fn from_profile(profile: &ProfileConfig) -> Self {
        // Python-compat normalization. `sie_config.model_registry`
        // canonicalizes `adapter_options` via `not any(values)`, which in
        // Python treats every falsy scalar (None, 0, 0.0, False, "", [],
        // {}) as "empty". If we don't mirror that here, the gateway's
        // `compute_bundle_config_hash` can diverge from the config
        // service's hash for data like `{"flag": 0}` — the config
        // service would strip the field and hash `{}`, the gateway would
        // keep it and hash `{"flag": 0}`, and every worker in that
        // bundle would sit in `pending_workers` forever because its
        // advertised `bundle_config_hash` never matches the gateway's
        // expected hash. See `canonicalize_adapter_options` for the
        // exact predicate.
        let adapter_options = profile
            .adapter_options
            .clone()
            .and_then(canonicalize_adapter_options);

        Self {
            kv_budget_tokens: profile.kv_budget_tokens,
            adapter_path: profile.adapter_path.clone(),
            max_batch_tokens: profile.max_batch_tokens,
            compute_precision: profile.compute_precision.clone(),
            max_output_tokens: profile.max_output_tokens,
            adapter_options,
            grammar_profile: profile.grammar_profile.clone(),
            chat_template_kwargs: profile.chat_template_kwargs.clone(),
        }
    }
}

/// Mirror of Python's `not any(adapter_opts.values())` falsy check.
///
/// Returns `None` if `opts` is an object whose values are ALL Python-falsy
/// (null, `false`, `0`, `0.0`, `""`, empty array, empty object). Otherwise
/// returns `Some(opts)` unchanged.
fn canonicalize_adapter_options(opts: serde_json::Value) -> Option<serde_json::Value> {
    if let serde_json::Value::Object(map) = opts {
        let compact: serde_json::Map<String, serde_json::Value> = map
            .into_iter()
            .filter(
                |(_, value)| !matches!(value, serde_json::Value::Object(inner) if inner.is_empty()),
            )
            .collect();
        let all_falsy = compact.values().all(|v| match v {
            serde_json::Value::Null => true,
            serde_json::Value::Bool(b) => !*b,
            serde_json::Value::Number(n) => {
                n.as_f64().map(|f| f == 0.0).unwrap_or(false)
                    || n.as_i64().map(|i| i == 0).unwrap_or(false)
                    || n.as_u64().map(|u| u == 0).unwrap_or(false)
            }
            serde_json::Value::String(s) => s.is_empty(),
            serde_json::Value::Array(a) => a.is_empty(),
            serde_json::Value::Object(o) => o.is_empty(),
        });
        if all_falsy {
            return None;
        }
        return Some(serde_json::Value::Object(compact));
    }
    Some(opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canonical_profile_basic() {
        let profile = ProfileConfig {
            kv_budget_tokens: None,
            max_output_tokens: None,
            grammar_profile: None,
            chat_template_kwargs: Some(serde_json::json!({"enable_thinking": true})),
            reasoning_effort: None,
            adapter_path: Some("module:Adapter".into()),
            max_batch_tokens: Some(4096),
            compute_precision: Some("float16".into()),
            adapter_options: None,
            extends: None,
        };
        let canonical = CanonicalProfile::from_profile(&profile);
        assert_eq!(canonical.adapter_path, Some("module:Adapter".into()));
        assert_eq!(canonical.max_batch_tokens, Some(4096));
        assert_eq!(canonical.compute_precision, Some("float16".into()));
        assert_eq!(
            canonical.chat_template_kwargs,
            Some(serde_json::json!({"enable_thinking": true}))
        );
        assert!(canonical.adapter_options.is_none());
    }

    #[test]
    fn test_canonical_profile_strips_null_only_options() {
        let profile = ProfileConfig {
            kv_budget_tokens: None,
            max_output_tokens: None,
            grammar_profile: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            adapter_path: Some("mod:A".into()),
            max_batch_tokens: None,
            compute_precision: None,
            adapter_options: Some(serde_json::json!({"key": null})),
            extends: None,
        };
        let canonical = CanonicalProfile::from_profile(&profile);
        assert!(canonical.adapter_options.is_none());
    }

    #[test]
    fn test_canonical_profile_strips_false_only_options() {
        let profile = ProfileConfig {
            kv_budget_tokens: None,
            max_output_tokens: None,
            grammar_profile: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            adapter_path: Some("mod:A".into()),
            max_batch_tokens: None,
            compute_precision: None,
            adapter_options: Some(serde_json::json!({"enabled": false})),
            extends: None,
        };
        let canonical = CanonicalProfile::from_profile(&profile);
        assert!(canonical.adapter_options.is_none());
    }

    #[test]
    fn test_canonical_profile_keeps_meaningful_options() {
        let opts = serde_json::json!({"batch_size": 32, "key": null});
        let profile = ProfileConfig {
            kv_budget_tokens: None,
            max_output_tokens: None,
            grammar_profile: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            adapter_path: Some("mod:A".into()),
            max_batch_tokens: None,
            compute_precision: None,
            adapter_options: Some(opts.clone()),
            extends: None,
        };
        let canonical = CanonicalProfile::from_profile(&profile);
        assert_eq!(canonical.adapter_options, Some(opts));
    }

    #[test]
    fn test_canonical_profile_drops_empty_nested_option_maps() {
        let profile = ProfileConfig {
            kv_budget_tokens: None,
            max_output_tokens: None,
            grammar_profile: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            adapter_path: Some("mod:A".into()),
            max_batch_tokens: None,
            compute_precision: None,
            adapter_options: Some(serde_json::json!({
                "loadtime": {},
                "runtime": {"pooling": "cls"}
            })),
            extends: None,
        };
        let canonical = CanonicalProfile::from_profile(&profile);
        assert_eq!(
            canonical.adapter_options,
            Some(serde_json::json!({"runtime": {"pooling": "cls"}}))
        );
    }

    #[test]
    fn test_canonical_profile_conformance_vectors() {
        // Generic flat canonicalizer: strip an options map to None when every
        // value is falsy (0, 0.0, "", [], {}, None, False) and drop empty nested
        // maps. The config service must match or `compute_bundle_config_hash`
        // diverges and every worker in the affected bundle sits in
        // `pending_workers` forever. These vectors are shared with the sie_config
        // and sie_server Python suites — see
        // `conformance/bundle_config_hash/canonical_profile_falsy_vectors.json`
        // — so all three implementations stay in lockstep (#1542). The
        // `transform` cases pin the loadtime/runtime compaction that real
        // profiles use, which the worker's structured canonicalizer also honors.
        let raw = include_str!(
            "../../../../conformance/bundle_config_hash/canonical_profile_falsy_vectors.json"
        );
        let vectors: serde_json::Value = serde_json::from_str(raw).expect("valid conformance JSON");

        let canonicalize = |opts: &serde_json::Value| {
            CanonicalProfile::from_profile(&ProfileConfig {
                kv_budget_tokens: None,
                max_output_tokens: None,
                grammar_profile: None,
                chat_template_kwargs: None,
                reasoning_effort: None,
                adapter_path: Some("mod:A".into()),
                max_batch_tokens: None,
                compute_precision: None,
                adapter_options: Some(opts.clone()),
                extends: None,
            })
            .adapter_options
        };

        for case in vectors["strip_to_none"]
            .as_array()
            .expect("strip_to_none array")
        {
            let opts = &case["adapter_options"];
            let name = case["name"].as_str().unwrap_or("?");
            assert!(
                canonicalize(opts).is_none(),
                "case {name}: expected falsy-only options {opts:?} to strip to None"
            );
        }

        for case in vectors["keep_unchanged"]
            .as_array()
            .expect("keep_unchanged array")
        {
            let opts = &case["adapter_options"];
            let name = case["name"].as_str().unwrap_or("?");
            let got = canonicalize(opts);
            assert_eq!(
                got.as_ref(),
                Some(opts),
                "case {name}: expected meaningful options to be kept unchanged"
            );
        }

        for case in vectors["transform"].as_array().expect("transform array") {
            let opts = &case["adapter_options"];
            let name = case["name"].as_str().unwrap_or("?");
            let expected = &case["expected"];
            let got = canonicalize(opts);
            if expected.is_null() {
                assert!(
                    got.is_none(),
                    "case {name}: expected {opts:?} to canonicalize to None"
                );
            } else {
                assert_eq!(
                    got.as_ref(),
                    Some(expected),
                    "case {name}: unexpected canonicalization of {opts:?}"
                );
            }
        }
    }

    #[test]
    fn test_canonical_profile_keeps_nonzero_numbers() {
        let profile = ProfileConfig {
            kv_budget_tokens: None,
            max_output_tokens: None,
            grammar_profile: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            adapter_path: Some("mod:A".into()),
            max_batch_tokens: None,
            compute_precision: None,
            adapter_options: Some(serde_json::json!({"x": 1})),
            extends: None,
        };
        let canonical = CanonicalProfile::from_profile(&profile);
        assert!(canonical.adapter_options.is_some());
    }

    #[test]
    fn test_canonical_profile_equality() {
        let p1 = ProfileConfig {
            kv_budget_tokens: None,
            max_output_tokens: None,
            grammar_profile: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            adapter_path: Some("mod:A".into()),
            max_batch_tokens: Some(4096),
            compute_precision: None,
            adapter_options: None,
            extends: None,
        };
        let p2 = p1.clone();
        assert_eq!(
            CanonicalProfile::from_profile(&p1),
            CanonicalProfile::from_profile(&p2)
        );
    }

    #[test]
    fn test_model_config_yaml_deserialization() {
        let yaml = r#"
name: BAAI/bge-m3
profiles:
  default:
    adapter_path: "module:Adapter"
    max_batch_tokens: 4096
pool: customer-a
"#;
        let config: ModelConfig = serde_saphyr::from_str(yaml).unwrap();
        assert_eq!(config.name, "BAAI/bge-m3");
        assert_eq!(config.pool, Some("customer-a".into()));
        assert_eq!(config.profiles.len(), 1);
        assert_eq!(
            config.profiles["default"].adapter_path,
            Some("module:Adapter".into())
        );
    }

    #[test]
    fn remote_routing_accepts_worker_null_fields_and_default_triggers() {
        for policy in ["remote_only", "fallback"] {
            let wire = json!({"policy": policy, "fallback_profile":
                if policy == "fallback" { Some("remote") } else { None },
                "triggers": null, "wake_above": null, "sleep_below": null,
                "window_s": null, "cooldown_s": null});
            let routing: RoutingConfig = serde_json::from_value(wire).unwrap();
            assert_eq!(
                routing.permits(FallbackTrigger::Provisioning),
                policy == "fallback"
            );
            assert_eq!(
                routing.permits(FallbackTrigger::ModelLoading),
                policy == "fallback"
            );
            assert!(!routing.permits(FallbackTrigger::Saturated));
            assert!(!routing.permits(FallbackTrigger::Unhealthy));
        }
    }

    #[test]
    fn remote_routing_refuses_malformed_or_cross_policy_authority() {
        for wire in [
            json!({"policy":"unknown"}),
            json!({"policy":"remote_only", "triggers":[]}),
            json!({"policy":"remote_only", "fallback_profile":"remote"}),
            json!({"policy":"fallback"}),
            json!({"policy":"fallback", "fallback_profile":""}),
            json!({"policy":"fallback", "fallback_profile":"remote", "triggers":[]}),
            json!({"policy":"fallback", "fallback_profile":"remote", "triggers":["provisioning","provisioning"]}),
            json!({"policy":"fallback", "fallback_profile":"remote", "triggers":["always"]}),
            json!({"policy":"fallback", "fallback_profile":"remote", "wake_above":1}),
            json!({"policy":"fallback", "fallback_profile":"remote", "upstream":"caller-endpoint"}),
            json!({"policy":"threshold", "fallback_profile":"remote"}),
            json!({"policy":"threshold", "fallback_profile":"remote", "wake_above":2,
                "sleep_below":2, "window_s":1, "cooldown_s":1}),
            json!({"policy":"threshold", "fallback_profile":"remote", "wake_above":2,
                "sleep_below":1, "window_s":0, "cooldown_s":1}),
            json!({"policy":"threshold", "fallback_profile":"remote", "wake_above":2,
                "sleep_below":1, "window_s":86401, "cooldown_s":1}),
            json!({"policy":"threshold", "fallback_profile":"remote", "wake_above":2,
                "sleep_below":1, "window_s":1, "cooldown_s":1, "triggers":["provisioning"]}),
        ] {
            assert!(
                serde_json::from_value::<RoutingConfig>(wire.clone()).is_err(),
                "{wire}"
            );
        }
        assert!(serde_saphyr::from_str::<RoutingConfig>(
            "policy: threshold\nfallback_profile: remote\nwake_above: .inf\nsleep_below: 1\nwindow_s: 1\ncooldown_s: 1\n"
        ).is_err());
        let threshold: RoutingConfig = serde_json::from_value(json!({"policy":"threshold",
            "fallback_profile":"remote", "wake_above":2, "sleep_below":1,
            "window_s":1, "cooldown_s":1}))
        .unwrap();
        assert!(threshold.permits(FallbackTrigger::Provisioning));
    }

    #[test]
    fn test_model_config_with_a_routing_block_still_parses() {
        let yaml = r#"
sie_id: acme/hybrid
hf_id: acme/hybrid
routing:
  policy: fallback
  fallback_profile: remote
  triggers: [model_loading, unhealthy]
profiles:
  default:
    adapter_path: "module:Adapter"
    max_batch_tokens: 4096
  remote:
    adapter_path: "sie_server.adapters.remote.sie:SieUpstreamAdapter"
    max_batch_tokens: 4096
    adapter_options:
      loadtime:
        upstream: team-sie
        upstream_model: acme/hybrid
"#;
        let from_yaml: ModelConfig = serde_saphyr::from_str(yaml).unwrap();
        let value: serde_json::Value = serde_saphyr::from_str(yaml).unwrap();
        let from_json: ModelConfig = serde_json::from_value(value).unwrap();
        for config in [from_yaml, from_json] {
            assert_eq!(config.name, "acme/hybrid");
            let routing = config.routing.as_ref().unwrap();
            assert_eq!(routing.policy, RoutingPolicy::Fallback);
            assert!(routing.permits(FallbackTrigger::ModelLoading));
            assert!(routing.permits(FallbackTrigger::Unhealthy));
            assert!(!routing.permits(FallbackTrigger::Provisioning));
            let wire = serde_json::to_value(&config).unwrap();
            let roundtrip: ModelConfig = serde_json::from_value(wire).unwrap();
            assert_eq!(roundtrip.routing, config.routing);
            assert_eq!(config.profiles.len(), 2);
        }
    }

    #[test]
    fn test_profile_output_caps_are_inheritance_resolved_and_route_scoped() {
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
sie_id: acme/generator
tasks:
  generate:
    context_length: 262144
    max_output_tokens: 4096
profiles:
  default:
    adapter_path: module:Adapter
  long:
    extends: default
    max_output_tokens: 32768
  thinking:
    extends: long
  sibling:
    extends: default
"#,
        )
        .unwrap();

        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        assert_eq!(extras.max_output_tokens, Some(4096));
        assert_eq!(extras.profile_max_output_tokens.get("long"), Some(&32768));
        assert_eq!(
            extras.profile_max_output_tokens.get("thinking"),
            Some(&32768)
        );
        assert!(!extras.profile_max_output_tokens.contains_key("default"));
        assert!(!extras.profile_max_output_tokens.contains_key("sibling"));
    }

    fn vector_entry(config: &Value, name: &str, profile: &str) -> ModelEntry {
        ModelEntry {
            name: name.to_string(),
            canonical_base_model: name.to_string(),
            canonical_profile: profile.to_string(),
            pool: None,
            bundles: Vec::new(),
            adapter_modules: HashSet::new(),
            profile_names: HashSet::new(),
            profile_configs: HashMap::new(),
            info_extras: ModelInfoExtras::from_yaml_raw(config),
        }
    }

    #[test]
    fn test_reasoning_effort_shared_vectors() {
        let vectors: Value = serde_json::from_str(include_str!(
            "../../../../conformance/openai_generation/reasoning_effort_vectors.json"
        ))
        .unwrap();
        assert_eq!(
            reasoning_effort_malformed_message(),
            vectors["malformed_message"]
        );
        for case in vectors["cases"].as_array().unwrap() {
            let model = case["model"].as_str().unwrap();
            let entry = vector_entry(&vectors["models"][model]["config"], model, "default");
            let refusal = case["value"]
                .as_str()
                .and_then(|value| entry.reasoning_effort_refusal(value, model));
            assert_eq!(
                refusal.as_deref(),
                case.get("message").and_then(Value::as_str),
                "{}",
                case["name"]
            );
        }
        for (name, model) in vectors["models"].as_object().unwrap() {
            let config = &model["config"];
            let info = vector_entry(config, name, "default").to_model_info_value(false);
            assert_eq!(
                info["capabilities"]["reasoning"], model["capability"],
                "{name}"
            );
            let generate = &config["tasks"]["generate"];
            assert_eq!(info["context_length"], generate["context_length"], "{name}");
            assert_eq!(
                info["max_output_tokens"], generate["max_output_tokens"],
                "{name}"
            );
        }
    }

    #[test]
    fn test_a_profile_variant_reports_its_own_reasoning_and_limits() {
        let config = json!({
            "sie_id": "acme/hybrid",
            "tasks": {"generate": {"context_length": 16384, "max_output_tokens": 4096}},
            "profiles": {
                "default": {
                    "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter",
                    "reasoning_effort": {"default": "max", "values": {"low": {}, "max": {}}}
                },
                "relay": {
                    "adapter_path": "sie_server.adapters.remote.openai:OpenAIUpstreamAdapter",
                    "max_output_tokens": 32768,
                    "adapter_options": {"loadtime": {"max_seq_length": 131072}},
                    "reasoning_effort": {"values": {"low": {"upstream": "low"}, "max": {"upstream": "max"}}}
                },
                "relay-alias": {"extends": "relay"}
            },
            "routing": {"policy": "fallback", "fallback_profile": "relay"}
        });
        let bare = vector_entry(&config, "acme/hybrid", "default").to_model_info_value(false);
        assert_eq!(bare["context_length"], 16384);
        assert_eq!(bare["max_output_tokens"], 4096);
        assert_eq!(bare["capabilities"]["reasoning"]["default_effort"], "max");
        for profile in ["relay", "relay-alias"] {
            let variant = vector_entry(&config, &format!("acme/hybrid:{profile}"), profile);
            let info = variant.to_model_info_value(false);
            assert_eq!(info["context_length"], 131072, "{profile}");
            assert_eq!(info["max_output_tokens"], 32768, "{profile}");
            assert_eq!(
                info["capabilities"]["reasoning"]["effort"],
                json!(["low", "max"])
            );
            assert_eq!(
                info["capabilities"]["reasoning"]["default_effort"],
                Value::Null
            );
            assert_eq!(variant.reasoning_effort_refusal("low", "acme/hybrid"), None);
        }
    }

    #[test]
    fn test_a_model_without_a_generate_task_reports_no_reasoning_or_limits() {
        let config = json!({
            "sie_id": "acme/embedder",
            "tasks": {"encode": {"dense": {"dim": 8}}},
            "profiles": {"default": {"adapter_path": "module:Adapter"}}
        });
        let entry = vector_entry(&config, "acme/embedder", "default");
        let info = entry.to_model_info_value(false);
        assert_eq!(info["capabilities"]["reasoning"], Value::Null);
        assert_eq!(info["context_length"], Value::Null);
        assert_eq!(info["max_output_tokens"], Value::Null);
        assert!(entry
            .reasoning_effort_refusal("none", "acme/embedder")
            .is_some());
    }

    #[test]
    fn test_model_entry_effective_output_cap_does_not_widen_siblings() {
        let mut profile_caps = HashMap::new();
        profile_caps.insert("thinking".to_string(), 81920);
        let entry = |profile: &str| ModelEntry {
            name: format!("acme/generator:{profile}"),
            canonical_base_model: "acme/generator".to_string(),
            canonical_profile: profile.to_string(),
            pool: None,
            bundles: Vec::new(),
            adapter_modules: HashSet::new(),
            profile_names: HashSet::new(),
            profile_configs: HashMap::new(),
            info_extras: ModelInfoExtras {
                max_output_tokens: Some(4096),
                profile_max_output_tokens: profile_caps.clone(),
                ..ModelInfoExtras::default()
            },
        };

        assert_eq!(entry("thinking").effective_max_output_tokens(), Some(81920));
        assert_eq!(entry("sibling").effective_max_output_tokens(), Some(4096));
        assert_eq!(entry("default").effective_max_output_tokens(), Some(4096));
    }

    #[test]
    fn test_model_config_sie_id_alias() {
        let yaml = r#"
sie_id: my/model
profiles: {}
"#;
        let config: ModelConfig = serde_saphyr::from_str(yaml).unwrap();
        assert_eq!(config.name, "my/model");
    }

    #[test]
    fn test_model_config_json_roundtrip() {
        let config = ModelConfig {
            name: "test/model".into(),
            hf_revision: Some("0123456789abcdef0123456789abcdef01234567".into()),
            description: None,
            release_date: None,
            routing: None,
            adapter_module: Some("mod".into()),
            default_bundle: None,
            pool: Some("customer-a".into()),
            profiles: HashMap::new(),
            inputs: None,
            max_sequence_length: None,
            tasks: None,
        };
        let json = serde_json::to_string(&config).unwrap();
        let back: ModelConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.name, "test/model");
        assert_eq!(back.hf_revision, config.hf_revision);
        assert_eq!(back.adapter_module, Some("mod".into()));
        assert_eq!(back.pool, Some("customer-a".into()));
    }

    #[test]
    fn test_model_info_extras_defaults_dense_when_tasks_absent() {
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: example/model
inputs:
  text: true
"#,
        )
        .unwrap();

        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        assert_eq!(extras.outputs, vec!["dense"]);
        assert_eq!(extras.declared_tasks, None);
    }

    #[test]
    fn test_model_info_extras_declared_tasks_follow_the_worker_rule() {
        for (yaml, expected) in [
            ("tasks: {}\n", None),
            ("tasks:\n  encode: null\n", None),
            ("tasks:\n  generate: {}\n", Some(vec!["generate"])),
            (
                "tasks:\n  score: {}\n  encode:\n    dense: {}\n  extract: null\n",
                Some(vec!["encode", "score"]),
            ),
            (
                "tasks:\n  generate: {}\n  extract: {}\n  score: {}\n  encode:\n    dense:\n      dim: 4\n",
                Some(vec!["encode", "score", "extract", "generate"]),
            ),
        ] {
            let raw: serde_json::Value = serde_saphyr::from_str(yaml).unwrap();
            let extras = ModelInfoExtras::from_yaml_raw(&raw);
            assert_eq!(
                extras.declared_tasks,
                expected.map(|tasks| tasks.into_iter().map(String::from).collect::<Vec<_>>()),
                "{yaml}"
            );
        }
    }

    #[test]
    fn test_model_info_extras_does_not_invent_dense_for_non_encode_tasks() {
        // A score task should surface ``outputs=["score"]`` (matching the
        // Python ``ModelConfig.outputs`` property in
        // ``packages/sie_server/src/sie_server/config/model.py``), *not* a
        // synthesized ``"dense"``. ``dims`` stays empty because score has no
        // dimension to advertise.
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: example/reranker
inputs:
  text: true
tasks:
  score: {}
"#,
        )
        .unwrap();

        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        assert_eq!(extras.outputs, vec!["score"]);
        assert!(extras.dims.is_empty());
    }

    #[test]
    fn test_model_info_extras_lora_adapters_union_across_profiles() {
        // The model-level ``lora_adapters`` summary stays as the union
        // across profiles (back-compat for ``/v1/models`` consumers that
        // listed advertised adapters without caring about profile
        // scoping). The precise per-profile breakdown lives alongside
        // in ``profile_lora_adapters`` and is what the validation gate
        // checks (see ``test_per_profile_lora_capabilities_isolates_profiles``).
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: acme/qwen-lora
inputs:
  text: true
tasks:
  generate: {}
profiles:
  default:
    adapter_options:
      loadtime:
        lora_paths:
          acme-support: acme/support-lora
          acme-legal: acme/legal-lora
  a100:
    adapter_options:
      loadtime:
        lora_paths:
          acme-support: acme/support-lora
"#,
        )
        .unwrap();
        let mut names = ModelInfoExtras::from_yaml_raw(&raw)
            .lora_adapters
            .expect("lora_adapters present");
        names.sort();
        assert_eq!(
            names,
            vec!["acme-legal".to_string(), "acme-support".to_string()]
        );
    }

    #[test]
    fn test_per_profile_lora_capabilities_isolates_profiles() {
        // M10 regression: ``profile_lora_adapters`` must scope adapters
        // per declared profile, never collapse to the union. Profile A
        // carries [a1, a2]; profile B carries [b1]; the per-profile map
        // returns ONLY that profile's adapters on lookup.
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: acme/multi-profile-lora
inputs:
  text: true
tasks:
  generate: {}
profiles:
  default:
    adapter_options:
      loadtime:
        lora_paths:
          a1: acme/a1
          a2: acme/a2
  a100:
    adapter_options:
      loadtime:
        lora_paths:
          b1: acme/b1
"#,
        )
        .unwrap();
        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        let per_profile = extras
            .profile_lora_adapters
            .as_ref()
            .expect("profile_lora_adapters populated");
        let mut default_adapters = per_profile
            .get("default")
            .expect("default profile present")
            .clone();
        default_adapters.sort();
        assert_eq!(
            default_adapters,
            vec!["a1".to_string(), "a2".to_string()],
            "default profile must not include profile A100's adapters"
        );
        let a100_adapters = per_profile
            .get("a100")
            .expect("a100 profile present")
            .clone();
        assert_eq!(
            a100_adapters,
            vec!["b1".to_string()],
            "a100 profile must not include the default profile's adapters"
        );
        // And the union summary is still the deduped flatten.
        let mut union = extras
            .lora_adapters
            .as_ref()
            .expect("union present")
            .clone();
        union.sort();
        assert_eq!(
            union,
            vec!["a1".to_string(), "a2".to_string(), "b1".to_string()]
        );
    }

    #[test]
    fn test_model_info_extras_no_lora_adapters_when_absent() {
        let raw: serde_json::Value =
            serde_saphyr::from_str("name: m\ninputs:\n  text: true\ntasks:\n  generate: {}\n")
                .unwrap();
        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        assert!(extras.lora_adapters.is_none());
        assert!(extras.profile_lora_adapters.is_none());
    }

    #[test]
    fn test_model_info_extras_tools_capability_parsed() {
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: Qwen/Qwen3-4B-Instruct-2507
inputs:
  text: true
tasks:
  generate:
    context_length: 32768
    max_output_tokens: 4096
    capabilities:
      grammar: ["json_schema"]
      tools: true
"#,
        )
        .unwrap();
        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        assert_eq!(extras.tools_supported, Some(true));
    }

    #[test]
    fn test_model_info_extras_chat_capability_defaults_to_true() {
        let chat = |tasks: &str| {
            let raw: serde_json::Value =
                serde_saphyr::from_str(&format!("name: m\ntasks:\n{tasks}")).unwrap();
            ModelInfoExtras::from_yaml_raw(&raw).chat_supported
        };
        assert_eq!(chat("  generate: {}\n"), Some(true));
        assert_eq!(
            chat("  generate:\n    capabilities:\n      chat: false\n"),
            Some(false)
        );
        assert_eq!(chat("  score: {}\n"), None);
    }

    #[test]
    fn test_model_info_extras_streaming_capability_is_resolved_and_advertised() {
        let disabled: serde_json::Value = serde_saphyr::from_str(
            "name: m\ntasks:\n  generate:\n    capabilities:\n      streaming: false\n",
        )
        .unwrap();
        let defaulted: serde_json::Value =
            serde_saphyr::from_str("name: m\ntasks:\n  generate: {}\n").unwrap();

        let disabled_extras = ModelInfoExtras::from_yaml_raw(&disabled);
        let defaulted_extras = ModelInfoExtras::from_yaml_raw(&defaulted);

        assert_eq!(disabled_extras.streaming_supported, Some(false));
        assert_eq!(defaulted_extras.streaming_supported, Some(true));
        assert_eq!(
            ModelEntry {
                name: "m".to_string(),
                canonical_base_model: "m".to_string(),
                canonical_profile: "default".to_string(),
                pool: None,
                bundles: Vec::new(),
                adapter_modules: HashSet::new(),
                profile_names: HashSet::new(),
                profile_configs: HashMap::new(),
                info_extras: disabled_extras,
            }
            .to_model_info_value(false)["capabilities"]["streaming"],
            json!(false)
        );
    }

    #[test]
    fn test_model_info_extras_code_sql_guard_capabilities_parsed() {
        // Qwen3-4B-Instruct-2507 advertises code + sql (and tools); it is
        // not a guard model. Mirrors
        // ``packages/sie_server/models/Qwen__Qwen3-4B-Instruct-2507.yaml``.
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: Qwen/Qwen3-4B-Instruct-2507
inputs:
  text: true
tasks:
  generate:
    context_length: 32768
    max_output_tokens: 4096
    capabilities:
      grammar: ["json_schema", "regex", "ebnf"]
      tools: true
      code: true
      sql: true
"#,
        )
        .unwrap();
        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        assert!(extras.code);
        assert!(extras.sql);
        assert!(!extras.guard);

        // Qwen3.6-27B also advertises code + sql. Mirrors
        // ``packages/sie_server/models/Qwen__Qwen3.6-27B.yaml``.
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: Qwen/Qwen3.6-27B
inputs:
  text: true
tasks:
  generate:
    context_length: 32768
    max_output_tokens: 4096
    capabilities:
      grammar: ["json_schema", "regex"]
      tools: true
      code: true
      sql: true
"#,
        )
        .unwrap();
        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        assert!(extras.code);
        assert!(extras.sql);
        assert!(!extras.guard);

        // Granite Guardian 3.0-2b advertises guard only. Mirrors
        // ``packages/sie_server/models/ibm-granite__granite-guardian-3.0-2b.yaml``.
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: ibm-granite/granite-guardian-3.0-2b
inputs:
  text: true
tasks:
  generate:
    context_length: 8192
    max_output_tokens: 512
    capabilities:
      grammar: []
      tools: false
      guard: true
"#,
        )
        .unwrap();
        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        assert!(extras.guard);
        assert!(!extras.code);
        assert!(!extras.sql);
    }

    #[test]
    fn test_model_info_extras_code_sql_guard_default_false_when_absent() {
        // No ``capabilities`` block at all — all three default to false.
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: m
inputs:
  text: true
tasks:
  generate:
    context_length: 1024
    max_output_tokens: 512
"#,
        )
        .unwrap();
        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        assert!(!extras.code);
        assert!(!extras.sql);
        assert!(!extras.guard);
    }

    #[test]
    fn test_to_model_info_value_surfaces_code_sql_guard_flags() {
        // The three flags must surface inside the same ``capabilities``
        // JSON object as ``grammar``/``tools``, using snake_case wire keys.
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: Qwen/Qwen3-4B-Instruct-2507
inputs:
  text: true
tasks:
  generate:
    context_length: 32768
    max_output_tokens: 4096
    capabilities:
      grammar: ["json_schema"]
      tools: true
      code: true
      sql: true
"#,
        )
        .unwrap();
        let info_extras = ModelInfoExtras::from_yaml_raw(&raw);
        let entry = ModelEntry {
            name: "Qwen/Qwen3-4B-Instruct-2507".to_string(),
            canonical_base_model: "Qwen/Qwen3-4B-Instruct-2507".to_string(),
            canonical_profile: "default".to_string(),
            pool: None,
            bundles: Vec::new(),
            adapter_modules: HashSet::new(),
            profile_names: HashSet::new(),
            profile_configs: HashMap::new(),
            info_extras,
        };
        let body = entry.to_model_info_value(false);
        let caps = body
            .get("capabilities")
            .and_then(|c| c.as_object())
            .expect("capabilities block");
        assert_eq!(caps.get("code"), Some(&json!(true)));
        assert_eq!(caps.get("sql"), Some(&json!(true)));
        assert_eq!(caps.get("guard"), Some(&json!(false)));
    }

    #[test]
    fn test_model_info_extras_tools_capability_defaults_to_false() {
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: m
inputs:
  text: true
tasks:
  generate:
    context_length: 1024
    max_output_tokens: 512
"#,
        )
        .unwrap();
        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        assert_eq!(extras.tools_supported, Some(false));
    }

    #[test]
    fn test_model_info_extras_generate_task_surfaces_tokens_output() {
        // A generate task surfaces ``["tokens"]`` so
        // ``GET /v1/models`` advertises the capability accurately. Without
        // this, generate-only models report ``outputs=[]`` and downstream
        // clients can't tell what the model produces.
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: Qwen/Qwen3-4B-Instruct
inputs:
  text: true
tasks:
  generate:
    context_length: 32768
    max_output_tokens: 4096
"#,
        )
        .unwrap();

        let extras = ModelInfoExtras::from_yaml_raw(&raw);
        assert_eq!(extras.outputs, vec!["tokens"]);
    }

    #[test]
    fn test_supports_video_generation_requires_video_and_generate() {
        let video_gen = ModelInfoExtras::from_yaml_raw(
            &serde_saphyr::from_str(
                "name: m\ninputs:\n  text: true\n  video: true\ntasks:\n  generate: {}\n",
            )
            .unwrap(),
        );
        assert!(video_gen.supports_video_generation());
        let video_encode = ModelInfoExtras::from_yaml_raw(
            &serde_saphyr::from_str("name: m\ninputs:\n  video: true\ntasks:\n  encode: {}\n")
                .unwrap(),
        );
        assert!(!video_encode.supports_video_generation());
        let image_gen = ModelInfoExtras::from_yaml_raw(
            &serde_saphyr::from_str("name: m\ninputs:\n  image: true\ntasks:\n  generate: {}\n")
                .unwrap(),
        );
        assert!(!image_gen.supports_video_generation());
    }

    #[test]
    fn test_supports_vision_generation_requires_image_and_generate() {
        // Vision-capable generation model (image input + generate task).
        let vlm = ModelInfoExtras::from_yaml_raw(
            &serde_saphyr::from_str(
                "name: m\ninputs:\n  text: true\n  image: true\ntasks:\n  generate: {}\n",
            )
            .unwrap(),
        );
        assert!(vlm.supports_vision_generation());

        // Encode-only image model (CLIP/SigLIP-style: image input, no generate
        // task) must NOT pass the vision-generation gate.
        let encode_only = ModelInfoExtras::from_yaml_raw(
            &serde_saphyr::from_str(
                "name: m\ninputs:\n  text: true\n  image: true\ntasks:\n  encode: {}\n",
            )
            .unwrap(),
        );
        assert!(!encode_only.supports_vision_generation());

        // Text-only generation model: generates but no image input.
        let text_gen = ModelInfoExtras::from_yaml_raw(
            &serde_saphyr::from_str("name: m\ninputs:\n  text: true\ntasks:\n  generate: {}\n")
                .unwrap(),
        );
        assert!(!text_gen.supports_vision_generation());
    }

    #[test]
    fn test_lora_adapters_for_profile_returns_scoped_list() {
        // ``ModelEntry::lora_adapters_for_profile`` is the validation
        // primitive — must hand back ONLY the requested profile's
        // adapters even when sibling profiles declare different ones.
        // This is the seam the proxy.rs lora_adapter gate consumes.
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: acme/multi-profile-lora
inputs:
  text: true
tasks:
  generate: {}
profiles:
  default:
    adapter_options:
      loadtime:
        lora_paths:
          a1: acme/a1
  a100:
    adapter_options:
      loadtime:
        lora_paths:
          b1: acme/b1
"#,
        )
        .unwrap();
        let info_extras = ModelInfoExtras::from_yaml_raw(&raw);
        let entry = ModelEntry {
            name: "acme/multi-profile-lora".to_string(),
            canonical_base_model: "acme/multi-profile-lora".to_string(),
            canonical_profile: "default".to_string(),
            pool: None,
            bundles: Vec::new(),
            adapter_modules: HashSet::new(),
            profile_names: ["default".to_string(), "a100".to_string()]
                .iter()
                .cloned()
                .collect(),
            profile_configs: HashMap::new(),
            info_extras,
        };
        assert_eq!(
            entry.lora_adapters_for_profile("default"),
            Some(&vec!["a1".to_string()]),
        );
        assert_eq!(
            entry.lora_adapters_for_profile("a100"),
            Some(&vec!["b1".to_string()]),
        );
        // Profiles that exist but declare no adapters (or that don't
        // exist at all) both yield ``None`` here — the gate uses that
        // to reject any ``lora_adapter`` request against them.
        assert!(entry.lora_adapters_for_profile("missing").is_none());
    }

    #[test]
    fn test_to_model_info_value_advertises_per_profile_lora_breakdown() {
        // ``/v1/models`` must surface both the union (back-compat) and
        // the per-profile map (G-M10). Vanilla OpenAI clients keep
        // reading the union; consumers that need precise routing scope
        // read the per-profile breakdown without reverse-engineering it.
        let raw: serde_json::Value = serde_saphyr::from_str(
            r#"
name: acme/multi-profile-lora
inputs:
  text: true
tasks:
  generate: {}
profiles:
  default:
    adapter_options:
      loadtime:
        lora_paths:
          a1: acme/a1
  a100:
    adapter_options:
      loadtime:
        lora_paths:
          b1: acme/b1
"#,
        )
        .unwrap();
        let info_extras = ModelInfoExtras::from_yaml_raw(&raw);
        let entry = ModelEntry {
            name: "acme/multi-profile-lora".to_string(),
            canonical_base_model: "acme/multi-profile-lora".to_string(),
            canonical_profile: "default".to_string(),
            pool: None,
            bundles: Vec::new(),
            adapter_modules: HashSet::new(),
            profile_names: ["default".to_string(), "a100".to_string()]
                .iter()
                .cloned()
                .collect(),
            profile_configs: HashMap::new(),
            info_extras,
        };
        let body = entry.to_model_info_value(false);
        let caps = body
            .get("capabilities")
            .and_then(|c| c.as_object())
            .expect("capabilities block");
        // Union stays present for back-compat.
        let mut union: Vec<String> = caps
            .get("lora_adapters")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .expect("lora_adapters union present");
        union.sort();
        assert_eq!(union, vec!["a1".to_string(), "b1".to_string()]);
        // Per-profile breakdown carries the precise scope.
        let per_profile = caps
            .get("profile_lora_adapters")
            .and_then(|v| v.as_object())
            .expect("profile_lora_adapters present");
        let default_adapters: Vec<String> = per_profile
            .get("default")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .expect("default profile entry");
        assert_eq!(default_adapters, vec!["a1".to_string()]);
        let a100_adapters: Vec<String> = per_profile
            .get("a100")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .expect("a100 profile entry");
        assert_eq!(a100_adapters, vec!["b1".to_string()]);
    }

    fn entry_with_default_adapter(adapter_path: Option<&str>) -> ModelEntry {
        let mut profile_configs = HashMap::new();
        if let Some(adapter_path) = adapter_path {
            profile_configs.insert(
                "default".to_string(),
                CanonicalProfile {
                    kv_budget_tokens: None,
                    adapter_path: Some(adapter_path.to_string()),
                    max_batch_tokens: Some(8192),
                    compute_precision: None,
                    max_output_tokens: None,
                    adapter_options: None,
                    grammar_profile: None,
                    chat_template_kwargs: None,
                },
            );
        }
        ModelEntry {
            name: "acme/model".to_string(),
            canonical_base_model: "acme/model".to_string(),
            canonical_profile: "default".to_string(),
            pool: None,
            bundles: Vec::new(),
            adapter_modules: HashSet::new(),
            profile_names: profile_configs.keys().cloned().collect(),
            profile_configs,
            info_extras: ModelInfoExtras::default(),
        }
    }

    #[test]
    fn test_served_by_names_the_upstream_of_a_remote_default_profile() {
        let mut remote =
            entry_with_default_adapter(Some("sie_server.adapters.remote.sie:SieUpstreamAdapter"));
        assert_eq!(remote.served_by(), ServedBy::Remote { upstream: None });
        remote
            .profile_configs
            .get_mut("default")
            .unwrap()
            .adapter_options = Some(json!({"loadtime": {"upstream": "team-sie"}}));
        assert_eq!(
            remote.served_by(),
            ServedBy::Remote {
                upstream: Some("team-sie".to_string())
            }
        );
        for adapter_path in [
            Some("sie_server.adapters.sentence_transformer:SentenceTransformerAdapter"),
            Some("sie_server.adapters.remote_lookalike:Adapter"),
            None,
        ] {
            assert_eq!(
                entry_with_default_adapter(adapter_path).served_by(),
                ServedBy::Local,
                "{adapter_path:?}"
            );
        }
    }

    #[test]
    fn test_routing_reports_remote_only_for_a_remote_default_profile() {
        for (adapter_path, kind) in [
            ("sie_server.adapters.remote.sie:SieUpstreamAdapter", "sie"),
            (
                "sie_server.adapters.remote.openai:OpenAIUpstreamAdapter",
                "openai",
            ),
        ] {
            let entry = entry_with_default_adapter(Some(adapter_path));
            assert_eq!(
                entry.to_model_info_value(false)["routing"],
                json!({"policy": "remote_only", "upstream_kind": kind}),
                "{adapter_path}"
            );
        }
    }

    #[test]
    fn test_routing_names_no_kind_for_a_remote_adapter_without_one() {
        let entry = entry_with_default_adapter(Some("sie_server.adapters.remote.other:Adapter"));
        assert_eq!(
            entry.to_model_info_value(false)["routing"],
            json!({"policy": "remote_only", "upstream_kind": null})
        );
    }

    #[test]
    fn test_routing_is_local_for_a_local_profile_or_none() {
        for adapter_path in [
            Some("sie_server.adapters.sentence_transformer:SentenceTransformerAdapter"),
            Some("sie_server.adapters.remote_lookalike:Adapter"),
            None,
        ] {
            let entry = entry_with_default_adapter(adapter_path);
            assert_eq!(
                entry.to_model_info_value(true)["routing"],
                json!({"policy": null, "upstream_kind": null}),
                "{adapter_path:?}"
            );
        }
    }

    #[test]
    fn test_every_remote_bundle_adapter_names_its_upstream_kind() {
        let bundle: serde_json::Value =
            serde_saphyr::from_str(include_str!("../../../sie_server/bundles/remote.yaml"))
                .expect("valid remote bundle YAML");
        let adapters: Vec<&str> = bundle["adapters"]
            .as_array()
            .expect("remote bundle lists adapters")
            .iter()
            .map(|adapter| adapter.as_str().expect("adapter module name"))
            .collect();
        assert!(!adapters.is_empty());
        for adapter in adapters {
            assert!(
                adapter.starts_with(REMOTE_ADAPTER_MODULE_PREFIX),
                "{adapter} in the remote bundle is not a remote adapter"
            );
            assert!(
                remote_adapter_upstream_kind(adapter).is_some(),
                "{adapter} needs an entry in REMOTE_ADAPTER_UPSTREAM_KINDS"
            );
        }
    }
}
