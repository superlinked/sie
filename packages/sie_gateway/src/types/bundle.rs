/// Recognised execution engines for the ``engine`` bundle field.
///
/// `pytorch` is the Python ``sie_server`` adapter image. `candle` is
/// the Rust ``sie-server-rust`` worker process backed by native Candle
/// execution.
///
/// Mirrors ``sie_config.model_registry.KNOWN_ENGINES`` on the Python
/// side. Drift is a quiet mis-routing footgun, so both ends are kept
/// in lock-step.
pub const KNOWN_ENGINES: &[&str] = &["pytorch", "candle"];

/// Default engine when a bundle YAML omits the field. Same as the
/// Python worker path. Kept as a separate constant so the asymmetric
/// "default vs known" contract reads cleanly as more native engines
/// land.
pub const DEFAULT_ENGINE: &str = "pytorch";

#[derive(Debug, Clone)]
pub struct BundleInfo {
    pub name: String,
    pub priority: i32,
    pub adapters: Vec<String>,
    /// Execution engine the bundle's worker image speaks, one of
    /// [`KNOWN_ENGINES`] — surfaced in routing logs, metrics, and the published ``WorkItem.engine`` so workers
    /// can verify they speak the right engine.
    pub engine: String,
}

impl BundleInfo {
    /// A bundle with the given fields, which have no defaults: `adapters`
    /// decides which models it serves, `priority` which bundle wins when
    /// several do (the lowest), and `engine` which workers accept its work.
    pub fn new(
        name: impl Into<String>,
        priority: i32,
        adapters: Vec<String>,
        engine: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            priority,
            adapters,
            engine: engine.into(),
        }
    }
}

/// Adapter-module prefixes considered legal for each engine.
///
/// The gateway's matcher intersects ``bundle.adapters`` with each
/// model's ``adapter_path`` modules — so a bundle that accidentally
/// lists an adapter outside this engine's namespace is caught at
/// config-load time rather than producing ``UnsupportedModel`` IPC
/// NAKs at runtime.
///
/// Returns an empty slice for unknown engines (caller decides what
/// to do — typically the load already rejected the bundle, so this
/// path is unreachable).
pub fn engine_adapter_prefixes(engine: &str) -> &'static [&'static str] {
    match engine {
        "pytorch" => &["sie_server.adapters."],
        "candle" => &["sie_server_rust.adapters.candle"],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_engine_adapter_prefixes() {
        assert_eq!(
            engine_adapter_prefixes("pytorch"),
            &["sie_server.adapters."]
        );
        assert_eq!(
            engine_adapter_prefixes("candle"),
            &["sie_server_rust.adapters.candle"]
        );
        // Unknown engine → empty slice. Caller is expected to have
        // already rejected the bundle by checking ``KNOWN_ENGINES``.
        assert!(engine_adapter_prefixes("future-engine").is_empty());
        assert!(engine_adapter_prefixes("unknown").is_empty());
    }

    #[test]
    fn test_known_engines_include_candle() {
        // Lock-step parity with sie_config.model_registry.KNOWN_ENGINES.
        assert_eq!(KNOWN_ENGINES, &["pytorch", "candle"]);
    }

    #[test]
    fn sealed_is_never_a_known_engine() {
        // #1841 guard rail: "sealed" is a SERVER-DERIVED dispatch marker for org
        // custom models — it must never be a client-pinnable engine. `parse_engine_pin`
        // rejects any `X-SIE-Engine` value outside KNOWN_ENGINES with a 400, so keeping
        // "sealed" out of this list is what stops a tenant from pinning `X-SIE-Engine:
        // sealed` onto a CATALOG model and jumping into the sealed lane. If you ever add
        // "sealed" here, add a compensating gate at the engine-pin parse first.
        assert!(!KNOWN_ENGINES.contains(&"sealed"));
    }
}
