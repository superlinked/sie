//! Queue request parsing: the JSON and MessagePack body decoders and the
//! field checks behind them.

use super::*;
use crate::handlers::shown_path::extended_path;

/// Parse request body once, extract both raw items and work params for queue mode.
///
/// `is_msgpack` is computed by the caller from the `content-type`
/// header before the request body is consumed, which lets us avoid
/// holding on to a full `HeaderMap` clone just to read two flags.
///
/// Items are returned as `rmpv::Value`. This lets msgpack request
/// bodies pass straight through to the worker without the old
/// `msgpack → rmpv::Value → serde_json::Value → msgpack` detour
/// (which in particular blew every `bin` field up into a
/// `Vec<serde_json::Value::Number>` — ~16 MiB of allocations per
/// 1 MiB of binary input). JSON bodies are converted to `rmpv` once
/// via [`json_item_to_rmpv`]. Known native media byte fields are
/// base64-decoded into msgpack `bin` to mirror the worker's typed JSON
/// decode; the rest of the JSON item shape is converted cheaply and
/// losslessly.
/// Failure modes for :func:`parse_queue_request`. ``Generic`` keeps
/// the walking-skeleton's string-based wire-error behaviour (caller wraps in a
/// generic 400). ``PreBuilt`` carries an already-shaped OpenAI error
/// envelope so grammar safety violations can surface with
/// their precise ``param`` / ``code`` rather than being re-wrapped.
#[derive(Debug)]
pub enum QueueParseError {
    /// Caller surfaces as a generic 400 with the message body.
    Generic(String),
    /// Caller returns the response verbatim (already 400 with the
    /// correct OpenAI envelope).
    PreBuilt(Response),
}

impl From<String> for QueueParseError {
    fn from(s: String) -> Self {
        QueueParseError::Generic(s)
    }
}

// The body-parse helpers below all carry an ``Err`` arm shaped as a
// fully-built ``axum::response::Response`` so grammar
// validation can surface the precise OpenAI envelope (``param`` /
// ``code``) without re-wrapping. ``Response`` is large (>128 B) so
// clippy::result_large_err fires; we accept the cost — boxing
// would force every caller to dereference at the recovery site and
// match the pre-existing ``ChatParamsResult::Err(Response)`` shape.
#[allow(clippy::result_large_err)]
pub fn parse_queue_request(
    body: &[u8],
    is_msgpack: bool,
    endpoint: &str,
) -> Result<(Vec<rmpv::Value>, publisher::WorkParams), QueueParseError> {
    let (items, params) = if is_msgpack {
        parse_queue_request_msgpack(body, endpoint)?
    } else {
        parse_queue_request_json(body, endpoint)?
    };
    validate_queue_item_shapes(endpoint, &items, &params)?;
    Ok((items, params))
}

pub(crate) const MAX_SCORE_ITEMS: usize = 1000;
pub(crate) const MAX_EMBEDDING_INPUTS: usize = 256;
/// Mirrors `sie_server.core.extract_cost.MAX_EXTRACT_LABELS`, which the
/// server's HTTP API enforces on `params.labels`.
pub(crate) const MAX_EXTRACT_LABELS: usize = 1000;

/// Labels an extract request carries: `params.labels` plus every label of
/// `params.options.label_groups`. A group whose value is not an array counts
/// as one label.
pub(crate) fn extract_label_count(params: &publisher::WorkParams) -> usize {
    let labels = params.labels.as_ref().map_or(0, Vec::len);
    let grouped = params
        .options
        .as_ref()
        .and_then(|options| options.get("label_groups"))
        .and_then(serde_json::Value::as_object)
        .map_or(0, |groups| {
            groups
                .values()
                .map(|group| group.as_array().map_or(1, Vec::len))
                .fold(0usize, usize::saturating_add)
        });
    labels.saturating_add(grouped)
}

/// Reject queue-request bodies whose per-item / query shapes the worker
/// cannot consume, at ingress, instead of forwarding them to a GPU lane
/// where they NAK and burn ~15s of in-lane retries before surfacing a 500.
///
/// The worker's typed contract (ScoreRequest.query: Item, {Encode,Score,
/// Extract}Request.items: list[Item]) requires every query and every work
/// item to be a map/object. Well-formed SDK traffic (msgpack AND correctly
/// shaped JSON) always satisfies this, so this only rejects malformed
/// bodies and leaves the happy path byte-identical.
///
/// Runs on the shared rmpv representation both wire paths converge on, so a
/// single call from `parse_queue_request` closes the class for JSON and
/// msgpack alike.
#[allow(clippy::result_large_err)]
fn validate_queue_item_shapes(
    endpoint: &str,
    items: &[rmpv::Value],
    params: &publisher::WorkParams,
) -> Result<(), QueueParseError> {
    // `generate` carries no items array (prompt/sampling live under
    // params.generate); skip it entirely.
    if endpoint == "generate" {
        return Ok(());
    }

    // score: a PRESENT query must be a map. A missing query defaults to an
    // empty map upstream (work_params_from_json / _from_rmpv), which is a
    // Map and passes, so this only rejects an explicit non-map query
    // (string / number / array / null).
    if endpoint == "score" {
        if items.is_empty() {
            return Err("'items' must contain at least one candidate"
                .to_string()
                .into());
        }
        if items.len() > MAX_SCORE_ITEMS {
            return Err(
                format!("'items' must contain at most {MAX_SCORE_ITEMS} candidates").into(),
            );
        }
        if let Some(query) = params.query_item.as_ref() {
            if !matches!(query, rmpv::Value::Map(_)) {
                return Err("'query' must be an object".to_string().into());
            }
            validate_item_text(query, "query")?;
        }
    }

    if endpoint == "extract" && extract_label_count(params) > MAX_EXTRACT_LABELS {
        return Err(format!(
            "'labels' and 'options.label_groups' must contain at most {MAX_EXTRACT_LABELS} labels together"
        )
        .into());
    }

    // Every work item must be a map/object.
    for (index, item) in items.iter().enumerate() {
        if !matches!(item, rmpv::Value::Map(_)) {
            return Err(format!("item at index {index} must be an object").into());
        }
        if endpoint == "extract" {
            validate_extract_item(item, index)?;
        } else {
            validate_item_text(item, &format!("items[{index}]"))?;
        }
        if endpoint == "encode" && !item_has_content(item) {
            return Err(format!(
                "items[{index}] has no content: set one of {}",
                ITEM_CONTENT_FIELDS.join(", ")
            )
            .into());
        }
    }

    Ok(())
}

/// Whether an item carries content the worker will keep. An item has content
/// when `text` or a media field holds a non-null value. The worker reads
/// `content` as an alias for `text` only when the item has no `text` key, so
/// `content` counts only then. A MessagePack map may repeat a key and the
/// worker keeps the last value, so the last entry of each key decides. An
/// empty value (`""`, `[]`) counts as present and is left to the model to
/// judge. Only encode is checked: some extractors read an item's `metadata`
/// alone, and score items are left to the worker.
fn item_has_content(item: &rmpv::Value) -> bool {
    let Some(fields) = item.as_map() else {
        return false;
    };
    let kept = |name: &str| {
        fields
            .iter()
            .rev()
            .find(|(key, _)| rmpv_key_eq(key, name))
            .map(|(_, value)| value)
    };
    let text = match kept("text") {
        Some(value) => !value.is_nil(),
        None => kept(ITEM_TEXT_ALIAS).is_some_and(|value| !value.is_nil()),
    };
    text || ITEM_CONTENT_FIELDS
        .iter()
        .filter(|field| **field != "text")
        .any(|field| kept(field).is_some_and(|value| !value.is_nil()))
}

/// Item fields that carry content. A body without `items` (or the `input` /
/// `inputs` aliases) is read as a single item only when it has one of these;
/// otherwise there is nothing to run and the request is refused at ingress.
const ITEM_CONTENT_FIELDS: [&str; 5] = ["text", "images", "audio", "video", "document"];

/// The worker reads `content` as an alias for `text` when `text` is absent, so
/// it counts as item content wherever `ITEM_CONTENT_FIELDS` does.
const ITEM_TEXT_ALIAS: &str = "content";

const MISSING_ITEMS_MESSAGE: &str = "field 'items' is required";

/// `Item.text` is `str | None` in the worker contract; any other type would
/// only fail inside the adapter.
fn validate_item_text(item: &rmpv::Value, path: &str) -> Result<(), String> {
    let Some(fields) = item.as_map() else {
        return Ok(());
    };
    // A MessagePack map may repeat a key, and the worker keeps the last value,
    // so every `text` entry is checked, not only the first.
    if fields
        .iter()
        .any(|(k, v)| rmpv_key_eq(k, "text") && !v.is_nil() && v.as_str().is_none())
    {
        return Err(format!("{path}.text must be a string or null"));
    }
    Ok(())
}

/// Validate caller types before a cold local route can acquire bridge authority.
/// Both wire formats converge here; media remains binary, never JSON-expanded.
fn validate_extract_item(item: &rmpv::Value, index: usize) -> Result<(), String> {
    let fields = item.as_map().expect("caller checked item map");
    for field in ["id", "text"] {
        if rmpv_map_get(fields, field).is_some_and(|v| !v.is_nil() && v.as_str().is_none()) {
            return Err(format!("items[{index}].{field} must be a string or null"));
        }
    }
    if rmpv_map_get(fields, "metadata").is_some_and(|v| !v.is_nil() && v.as_map().is_none()) {
        return Err(format!("items[{index}].metadata must be an object or null"));
    }
    if rmpv_map_get(fields, "metadata")
        .and_then(rmpv::Value::as_map)
        .is_some_and(|map| map.iter().any(|(key, _)| key.as_str().is_none()))
    {
        return Err(format!("items[{index}].metadata keys must be strings"));
    }
    for field in ["audio", "video", "document", "images"] {
        let Some(value) = rmpv_map_get(fields, field).filter(|v| !v.is_nil()) else {
            continue;
        };
        let media = if field == "images" {
            value
                .as_array()
                .ok_or_else(|| format!("items[{index}].images must be an array"))?
                .iter()
                .collect::<Vec<_>>()
        } else {
            vec![value]
        };
        for value in media {
            let map = value
                .as_map()
                .ok_or_else(|| format!("items[{index}].{field} must contain media objects"))?;
            if !matches!(rmpv_map_get(map, "data"), Some(rmpv::Value::Binary(_))) {
                return Err(format!("items[{index}].{field}.data must be binary media"));
            }
            if rmpv_map_get(map, "format").is_some_and(|v| !v.is_nil() && v.as_str().is_none()) {
                return Err(format!(
                    "items[{index}].{field}.format must be a string or null"
                ));
            }
            if field == "audio"
                && (map.iter().any(|(key, _)| {
                    !matches!(rmpv_key_str(key), Some("data" | "format" | "sample_rate"))
                }) || rmpv_map_get(map, "sample_rate")
                    .is_some_and(|v| !v.is_nil() && !v.as_i64().is_some_and(|rate| rate > 0)))
            {
                return Err(format!("items[{index}].audio has invalid fields"));
            }
        }
    }
    Ok(())
}

pub(super) fn validate_extract_params(params: Option<&rmpv::Value>) -> Result<(), String> {
    let Some(params) = params.filter(|v| !v.is_nil()) else {
        return Ok(());
    };
    let fields = params.as_map().ok_or("params must be an object or null")?;
    if rmpv_map_get(fields, "instruction").is_some_and(|v| !v.is_nil() && v.as_str().is_none()) {
        return Err("params.instruction must be a string or null".into());
    }
    if let Some(labels) = rmpv_map_get(fields, "labels").filter(|v| !v.is_nil()) {
        if !labels
            .as_array()
            .is_some_and(|labels| labels.iter().all(|v| v.as_str().is_some()))
        {
            return Err("params.labels must be an array of strings or null".into());
        }
    }
    for field in ["options", "output_schema"] {
        if rmpv_map_get(fields, field).is_some_and(|v| !v.is_nil() && v.as_map().is_none()) {
            return Err(format!("params.{field} must be an object or null"));
        }
    }
    if let Some(schema) = rmpv_map_get(fields, "output_schema").filter(|v| !v.is_nil()) {
        // Mirror sie_server.core.extract_cost without recursive traversal.
        let mut stack = vec![(schema, 1usize)];
        let mut values = 0usize;
        while let Some((value, depth)) = stack.pop() {
            values += 1;
            if values > 100_000 {
                return Err("params.output_schema exceeds 100000 values".into());
            }
            match value {
                rmpv::Value::Map(fields) => {
                    if depth > 128 {
                        return Err("params.output_schema exceeds 128 container levels".into());
                    }
                    stack.extend(fields.iter().map(|(_, value)| (value, depth + 1)));
                }
                rmpv::Value::Array(items) => {
                    if depth > 128 {
                        return Err("params.output_schema exceeds 128 container levels".into());
                    }
                    stack.extend(items.iter().map(|value| (value, depth + 1)));
                }
                _ => {}
            }
        }
    }
    if let Some(options) = rmpv_map_get(fields, "options").and_then(rmpv::Value::as_map) {
        if rmpv_map_get(options, "instruction").is_some_and(|v| !v.is_nil() && v.as_str().is_none())
        {
            return Err("params.options.instruction must be a string or null".into());
        }
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn parse_queue_request_json(
    body: &[u8],
    endpoint: &str,
) -> Result<(Vec<rmpv::Value>, publisher::WorkParams), QueueParseError> {
    let mut parsed: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| QueueParseError::Generic(format!("json decode: {}", e)))?;

    if !parsed.is_object() {
        return Err(QueueParseError::Generic(
            "Request body must be a JSON object".to_string(),
        ));
    }

    let params = work_params_from_json(&parsed, endpoint)?;

    // Generate requests have no ``items`` array — the prompt and sampling
    // params travel under ``WorkParams.generate`` instead.
    if endpoint == "generate" {
        return Ok((Vec::new(), params));
    }

    let items_json = if let Some(map) = parsed.as_object_mut() {
        if endpoint == "score" {
            match map.remove("items") {
                Some(serde_json::Value::Array(arr)) => arr,
                Some(_) => return Err("'items' must be an array".to_string().into()),
                None => Vec::new(),
            }
        } else if let Some(value) = map.remove("items") {
            match value {
                serde_json::Value::Array(arr) => arr,
                _ => return Err("'items' must be an array".to_string().into()),
            }
        } else if let Some(val) = map.remove("input") {
            match val {
                serde_json::Value::Array(arr) => arr,
                other => vec![other],
            }
        } else if let Some(value) = map.remove("inputs") {
            match value {
                serde_json::Value::Array(arr) => arr,
                _ => return Err("'inputs' must be an array".to_string().into()),
            }
        } else if map
            .keys()
            .any(|key| key == ITEM_TEXT_ALIAS || ITEM_CONTENT_FIELDS.contains(&key.as_str()))
        {
            vec![parsed]
        } else {
            return Err(MISSING_ITEMS_MESSAGE.to_string().into());
        }
    } else {
        vec![parsed]
    };

    let items = items_json
        .into_iter()
        .map(json_item_to_rmpv)
        .collect::<Result<Vec<_>, _>>()?;
    Ok((items, params))
}

#[allow(clippy::result_large_err)]
fn parse_queue_request_msgpack(
    body: &[u8],
    endpoint: &str,
) -> Result<(Vec<rmpv::Value>, publisher::WorkParams), QueueParseError> {
    let parsed: rmpv::Value = rmp_serde::from_slice(body)
        .map_err(|e| QueueParseError::Generic(format!("msgpack decode: {}", e)))?;

    // Parity with `parse_queue_request_json`: top-level must be a
    // map. The JSON path rejects scalars/arrays with 400 before we
    // ever reach a fallback, so reject the same shapes on the
    // msgpack path instead of silently turning e.g. a top-level
    // array into `items = vec![<array>]`, which would only fail
    // later in worker-specific ways.
    let mut map = match parsed {
        rmpv::Value::Map(m) => m,
        _ => {
            return Err(QueueParseError::Generic(
                "Request body must be a msgpack map".to_string(),
            ));
        }
    };

    let params = work_params_from_rmpv(&map, endpoint)?;

    if endpoint == "generate" {
        return Ok((Vec::new(), params));
    }

    let items: Vec<rmpv::Value> = if endpoint == "score" {
        match rmpv_map_remove(&mut map, "items") {
            Some(rmpv::Value::Array(arr)) => arr,
            Some(_) => return Err("'items' must be an array".to_string().into()),
            None => Vec::new(),
        }
    } else if let Some(value) = rmpv_map_remove(&mut map, "items") {
        match value {
            rmpv::Value::Array(arr) => arr,
            _ => return Err("'items' must be an array".to_string().into()),
        }
    } else if let Some(val) = rmpv_map_remove(&mut map, "input") {
        match val {
            rmpv::Value::Array(arr) => arr,
            other => vec![other],
        }
    } else if let Some(value) = rmpv_map_remove(&mut map, "inputs") {
        match value {
            rmpv::Value::Array(arr) => arr,
            _ => return Err("'inputs' must be an array".to_string().into()),
        }
    } else if !map.iter().any(|(key, _)| {
        rmpv_key_eq(key, ITEM_TEXT_ALIAS)
            || ITEM_CONTENT_FIELDS
                .iter()
                .any(|field| rmpv_key_eq(key, field))
    }) {
        return Err(MISSING_ITEMS_MESSAGE.to_string().into());
    } else {
        // No recognised items key — treat the remaining map as a
        // single item. Rebuild the map value (the original was
        // consumed above — `work_params_from_rmpv` only borrowed it
        // but the items-lookup calls used `rmpv_map_remove`, which
        // mutates; fields that the params extractor cares about are
        // still present because the remove helpers only strip the
        // items-related keys).
        vec![rmpv::Value::Map(map)]
    };

    Ok((items, params))
}

/// Remove the first entry whose key (string or binary UTF-8) matches
/// `key`, returning its value. Lookup is O(n) but n is the number of
/// top-level request fields (≤ ~10), so the cost is negligible and we
/// avoid allocating an intermediate map.
fn rmpv_map_remove(map: &mut Vec<(rmpv::Value, rmpv::Value)>, key: &str) -> Option<rmpv::Value> {
    let pos = map.iter().position(|(k, _)| rmpv_key_eq(k, key))?;
    Some(map.swap_remove(pos).1)
}

pub(super) fn rmpv_map_get<'a>(
    map: &'a [(rmpv::Value, rmpv::Value)],
    key: &str,
) -> Option<&'a rmpv::Value> {
    map.iter()
        .find(|(k, _)| rmpv_key_eq(k, key))
        .map(|(_, v)| v)
}

fn rmpv_key_eq(key: &rmpv::Value, expected: &str) -> bool {
    match key {
        rmpv::Value::String(s) => s.as_str() == Some(expected),
        // Python msgpack without strict_map_key=True emits bin keys.
        rmpv::Value::Binary(b) => std::str::from_utf8(b).ok() == Some(expected),
        _ => false,
    }
}

pub(super) fn rmpv_as_str(value: &rmpv::Value) -> Option<&str> {
    match value {
        rmpv::Value::String(s) => s.as_str(),
        _ => None,
    }
}

pub(super) fn rmpv_as_bool(value: &rmpv::Value) -> Option<bool> {
    match value {
        rmpv::Value::Boolean(b) => Some(*b),
        _ => None,
    }
}

fn rmpv_as_array(value: &rmpv::Value) -> Option<&[rmpv::Value]> {
    match value {
        rmpv::Value::Array(a) => Some(a),
        _ => None,
    }
}

fn score_grammar_error(field: &str, expected: &str) -> String {
    format!("'{field}' must be {expected}")
}

fn validate_score_rmpv_map_keys(
    entries: &[(rmpv::Value, rmpv::Value)],
    path: &str,
) -> Result<(), String> {
    let mut seen = std::collections::HashSet::with_capacity(entries.len());
    for (key, _) in entries {
        let rmpv::Value::String(key) = key else {
            return Err(if path.is_empty() {
                "score request field names must be MessagePack strings".to_string()
            } else {
                format!("'{path}' field names must be MessagePack strings")
            });
        };
        let Some(key) = key.as_str() else {
            return Err(if path.is_empty() {
                "score request field names must be valid UTF-8 MessagePack strings".to_string()
            } else {
                format!("'{path}' field names must be valid UTF-8 MessagePack strings")
            });
        };
        if !seen.insert(key) {
            let field = extended_path(path, |path| {
                let key = shown_model(key);
                if path.is_empty() {
                    key
                } else {
                    format!("{path}.{key}")
                }
            })
            .unwrap_or_else(|| path.to_string());
            return Err(format!("duplicate score request field '{field}'"));
        }
    }
    Ok(())
}

pub(super) fn validate_generate_rmpv_map_keys(
    entries: &[(rmpv::Value, rmpv::Value)],
    path: &str,
) -> Result<(), (String, String)> {
    let mut seen = std::collections::HashSet::with_capacity(entries.len());
    for (key, _) in entries {
        let rmpv::Value::String(key) = key else {
            let label = if path.is_empty() { "request" } else { path };
            return Err((
                format!("'{label}' field names must be MessagePack strings"),
                label.to_string(),
            ));
        };
        let Some(key) = key.as_str() else {
            let label = if path.is_empty() { "request" } else { path };
            return Err((
                format!("'{label}' field names must be valid UTF-8 MessagePack strings"),
                label.to_string(),
            ));
        };
        if !seen.insert(key) {
            let field = extended_path(path, |path| {
                let key = shown_model(key);
                if path.is_empty() {
                    key
                } else {
                    format!("{path}.{key}")
                }
            })
            .unwrap_or_else(|| path.to_string());
            return Err((format!("duplicate generate request field '{field}'"), field));
        }
    }
    Ok(())
}

pub(super) fn validate_generate_rmpv_json_value(
    value: &rmpv::Value,
    path: &str,
) -> Result<(), (String, String)> {
    match value {
        rmpv::Value::Map(entries) => {
            validate_generate_rmpv_map_keys(entries, path)?;
            for (key, value) in entries {
                let rmpv::Value::String(key) = key else {
                    unreachable!("map keys were validated above")
                };
                let child_path = extended_path(path, |path| {
                    let key = shown_model(key.as_str().expect("map key UTF-8 was validated above"));
                    if path.is_empty() {
                        key
                    } else {
                        format!("{path}.{key}")
                    }
                });
                validate_generate_rmpv_json_value(value, child_path.as_deref().unwrap_or(path))?;
            }
            Ok(())
        }
        rmpv::Value::Array(values) => {
            for (index, value) in values.iter().enumerate() {
                let child_path = extended_path(path, |path| format!("{path}[{index}]"));
                validate_generate_rmpv_json_value(value, child_path.as_deref().unwrap_or(path))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn validate_score_grammar_json(parsed: &Value) -> Result<(), String> {
    if let Some(instruction) = parsed.get("instruction") {
        if !instruction.is_null() && !instruction.is_string() {
            return Err(score_grammar_error("instruction", "a string or null"));
        }
    }

    match parsed.get("options") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Object(options)) => {
            if let Some(instruction) = options.get("instruction") {
                if !instruction.is_null() && !instruction.is_string() {
                    return Err(score_grammar_error(
                        "options.instruction",
                        "a string or null",
                    ));
                }
            }
            Ok(())
        }
        Some(_) => Err(score_grammar_error("options", "an object or null")),
    }
}

pub(super) fn validate_score_grammar_rmpv(
    parsed: &[(rmpv::Value, rmpv::Value)],
) -> Result<(), String> {
    validate_score_rmpv_map_keys(parsed, "")?;
    if let Some(instruction) = rmpv_map_get(parsed, "instruction") {
        if !matches!(instruction, rmpv::Value::Nil) && rmpv_as_str(instruction).is_none() {
            return Err(score_grammar_error("instruction", "a string or null"));
        }
    }

    match rmpv_map_get(parsed, "options") {
        None | Some(rmpv::Value::Nil) => Ok(()),
        Some(rmpv::Value::Map(options)) => {
            validate_score_rmpv_map_keys(options, "options")?;
            if let Some(instruction) = rmpv_map_get(options, "instruction") {
                if !matches!(instruction, rmpv::Value::Nil) && rmpv_as_str(instruction).is_none() {
                    return Err(score_grammar_error(
                        "options.instruction",
                        "a string or null",
                    ));
                }
            }
            Ok(())
        }
        Some(_) => Err(score_grammar_error("options", "an object or null")),
    }
}

pub(super) fn rmpv_string_array(value: &rmpv::Value) -> Option<Vec<String>> {
    rmpv_as_array(value).map(|arr| {
        arr.iter()
            .filter_map(|v| rmpv_as_str(v).map(String::from))
            .collect()
    })
}

/// Parse an OpenAI ``stop`` field from a JSON value: a string (→ a
/// single-element vec) OR an array of strings. A non-string scalar or a
/// non-string array entry is rejected with the same OpenAI-shaped 400 the
/// chat path uses. ``None`` / JSON ``null`` → ``Ok(None)`` (worker
/// default). An empty array → ``Ok(None)`` (nothing to stop on),
/// matching the chat path. Shared by the ``/v1/generate`` JSON parser and
/// reused for the msgpack parser via a small rmpv→json bridge.
#[allow(clippy::result_large_err)]
pub(super) fn parse_json_stop(
    value: Option<&serde_json::Value>,
) -> Result<Option<Vec<String>>, Response> {
    let invalid = || -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                "'stop' must be a string or array of strings",
                oai_type::INVALID_REQUEST,
                Some("stop"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response()
    };
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => {
            if let Some(s) = v.as_str() {
                Ok(Some(vec![s.to_string()]))
            } else if let Some(arr) = v.as_array() {
                let mut out: Vec<String> = Vec::with_capacity(arr.len());
                for entry in arr {
                    let Some(s) = entry.as_str() else {
                        return Err(invalid());
                    };
                    out.push(s.to_string());
                }
                if out.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(out))
                }
            } else {
                Err(invalid())
            }
        }
    }
}

/// Convert a small config-style `rmpv::Value` back to
/// `serde_json::Value` for the `options` / `output_schema` fields.
/// These are always tiny (a handful of flags/strings) and never
/// carry binary, so the conversion cost is negligible — and keeping
/// the `WorkParams` type stable here avoids a cascade of changes
/// into rest of the gateway that only cares about their structural
/// shape.
pub(super) fn rmpv_to_json_owned(value: &rmpv::Value) -> serde_json::Value {
    rmpv_to_json(value.clone())
}

/// Carry the typed encode ``params.output_dtype`` through the queue's existing
/// runtime-options field. Queue workers already resolve
/// ``request options > profile runtime > default`` from this object, so
/// overlaying the typed parameter here preserves the HTTP encode contract:
/// ``params.output_dtype > options.output_dtype > profile > default``.
///
/// A non-object ``options`` value is already outside the typed request
/// contract. Preserve it so this compatibility bridge does not silently turn
/// a malformed request into a different valid one; the existing worker-side
/// validation remains authoritative for that case.
pub(super) fn encode_options_with_output_dtype(
    options: Option<Value>,
    output_dtype: Option<Value>,
) -> Option<Value> {
    let Some(output_dtype) = output_dtype.filter(|value| !value.is_null()) else {
        return options;
    };

    match options {
        Some(Value::Object(mut options)) => {
            options.insert("output_dtype".to_string(), output_dtype);
            Some(Value::Object(options))
        }
        None | Some(Value::Null) => {
            let mut options = Map::new();
            options.insert("output_dtype".to_string(), output_dtype);
            Some(Value::Object(options))
        }
        malformed => malformed,
    }
}

/// Resolve the score instruction once at queue ingress so every worker engine
/// consumes the same canonical field. A present top-level string wins even
/// when it is empty; an absent or null top-level field promotes
/// `options.instruction` to match the typed Python API.
fn score_instruction_from_json(parsed: &Value) -> Option<String> {
    match parsed.get("instruction") {
        Some(Value::Null) | None => parsed
            .get("options")
            .and_then(|options| options.get("instruction"))
            .and_then(Value::as_str)
            .map(String::from),
        Some(instruction) => instruction.as_str().map(String::from),
    }
}

/// Msgpack twin of [`score_instruction_from_json`].
pub(super) fn score_instruction_from_rmpv(parsed: &[(rmpv::Value, rmpv::Value)]) -> Option<String> {
    match rmpv_map_get(parsed, "instruction") {
        Some(rmpv::Value::Nil) | None => rmpv_map_get(parsed, "options")
            .and_then(|options| match options {
                rmpv::Value::Map(options) => rmpv_map_get(options, "instruction"),
                _ => None,
            })
            .and_then(rmpv_as_str)
            .map(String::from),
        Some(instruction) => rmpv_as_str(instruction).map(String::from),
    }
}

/// Build the per-request :class:`WorkParams` from a JSON body.
///
/// Score grammar violations use the generic parse-error path, which the
/// caller maps to a 400 before dispatch. Generate grammar violations carry
/// an already-shaped OpenAI 400 response through ``PreBuilt``. Other generate
/// parse misses still flow through ``Ok(WorkParams)`` with
/// ``params.generate == None`` for existing downstream validation.
#[allow(clippy::result_large_err)]
pub(super) fn work_params_from_json(
    parsed: &serde_json::Value,
    endpoint: &str,
) -> Result<publisher::WorkParams, QueueParseError> {
    if endpoint == "score" {
        validate_score_grammar_json(parsed)?;
        crate::handlers::lora::validate_options(parsed.get("options"))?;
        return Ok(publisher::WorkParams {
            require_execution_authority_v1: false,
            output_types: None,
            instruction: score_instruction_from_json(parsed),
            is_query: false,
            options: parsed.get("options").cloned(),
            labels: None,
            output_schema: None,
            query_item: Some(
                parsed
                    .get("query")
                    .cloned()
                    .map(json_item_to_rmpv)
                    .transpose()?
                    .unwrap_or_else(|| rmpv::Value::Map(Vec::new())),
            ),
            generate: None,
            routing_key: None,
            prompt_cache_key: None,
            fallback_reason: None,
            numerical_admission_sha256: None,
        });
    }

    if endpoint == "generate" {
        return Ok(publisher::WorkParams {
            require_execution_authority_v1: false,
            options: parse_generate_options_field(parsed.get("options"))
                .map_err(QueueParseError::PreBuilt)?,
            generate: generate_params_from_json(parsed).map_err(QueueParseError::PreBuilt)?,
            ..Default::default()
        });
    }

    let nested_params = parsed.get("params");
    if endpoint == "extract" {
        validate_extract_params(nested_params.cloned().map(json_to_rmpv).as_ref())?;
    }
    let field = |key: &str| nested_params.and_then(|params| params.get(key));
    crate::handlers::lora::validate_options(field("options"))?;
    let options = if endpoint == "encode" {
        encode_options_with_output_dtype(field("options").cloned(), field("output_dtype").cloned())
    } else {
        field("options").cloned()
    };

    Ok(publisher::WorkParams {
        require_execution_authority_v1: false,
        output_types: field("output_types").and_then(|v| v.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        }),
        instruction: field("instruction")
            .and_then(|v| v.as_str())
            .map(String::from),
        is_query: field("is_query")
            .and_then(|v| v.as_bool())
            .or_else(|| {
                options
                    .as_ref()
                    .and_then(|value| value.get("is_query"))
                    .and_then(|v| v.as_bool())
            })
            .unwrap_or(false),
        options,
        labels: field("labels").and_then(|v| v.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        }),
        output_schema: field("output_schema").cloned(),
        query_item: None,
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    })
}

/// Parse the walking-skeleton ``/v1/generate/{model}`` JSON body shape into a
/// :class:`GenerateParams`. Returns ``Ok(None)`` when required fields are
/// missing or malformed — the caller surfaces a generic 400 in that case.
/// Returns ``Err(Response)`` when grammar validation fails;
/// that response is the precise OpenAI envelope and is returned
/// verbatim.
///
/// Text-only requests preserve the ``Prompt`` arm. Native image requests and
/// chat requests assemble the existing ``Messages`` arm so both reach the
/// worker's model-native template renderer.
#[allow(clippy::result_large_err)]
pub(super) fn generate_params_from_json(
    parsed: &serde_json::Value,
) -> Result<Option<publisher::GenerateParams>, Response> {
    let prompt = match parsed.get("prompt") {
        None | Some(serde_json::Value::Null) => return Ok(None),
        Some(serde_json::Value::String(prompt)) if !prompt.is_empty() => prompt.clone(),
        Some(serde_json::Value::String(_)) => return Ok(None),
        Some(_) => {
            return Err(sampler_bad_request(
                "'prompt' must be a string".to_string(),
                "prompt",
                oai_code::INVALID_REQUEST,
            ))
        }
    };
    let images = parse_native_generate_images(parsed.get("images"))?;
    // Granular `max_new_tokens` rejection so OpenAI-shaped error
    // envelopes carry the correct `param` field. Previously every
    // failure mode collapsed to `Ok(None)` and the caller emitted
    // `param: "prompt"` for all of them, which broke SDKs that branch
    // on `error.param`.
    let max_new_tokens = match parsed.get("max_new_tokens") {
        None | Some(serde_json::Value::Null) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'max_new_tokens' is required".to_string(),
                    oai_type::INVALID_REQUEST,
                    Some("max_new_tokens"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response())
        }
        Some(v) => match v.as_u64().and_then(|n| u32::try_from(n).ok()) {
            Some(n) => n,
            None => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        "'max_new_tokens' must be a positive integer fitting in u32".to_string(),
                        oai_type::INVALID_REQUEST,
                        Some("max_new_tokens"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response())
            }
        },
    };
    if max_new_tokens == 0 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                "'max_new_tokens' must be > 0".to_string(),
                oai_type::INVALID_REQUEST,
                Some("max_new_tokens"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response());
    }
    // Preserve absent-vs-explicit sampler semantics so profile defaults can
    // apply, while rejecting values that cannot execute faithfully.
    let temperature = match parsed.get("temperature") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && f >= 0.0 && f <= f32::MAX as f64 => Some(f as f32),
            _ => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        "'temperature' must be a finite number >= 0",
                        oai_type::INVALID_REQUEST,
                        Some("temperature"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response());
            }
        },
    };
    let top_p = match parsed.get("top_p") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && f > 0.0 && f <= 1.0 => Some(f as f32),
            _ => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        "'top_p' must be in (0, 1]",
                        oai_type::INVALID_REQUEST,
                        Some("top_p"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response());
            }
        },
    };
    // OpenAI accepts ``stop`` as a string OR an array of strings; a
    // non-string scalar / non-string array entry is a 400. The prior
    // code took ``as_array()`` only (silently dropping a string ``stop``)
    // and ``filter_map(as_str)`` (silently dropping non-string entries),
    // which both diverged from the chat path. Reuse the shared helper so
    // the two routes stay in lockstep.
    let stop = parse_json_stop(parsed.get("stop"))?;
    // SIE-native ``/v1/generate`` now advertises the same penalty
    // surface as the OpenAI chat path: range-validated in ``[-2.0,
    // 2.0]``, absent → worker sampler default. Out-of-range values
    // reject with the same 400 envelope shape so SDK error handling
    // stays uniform across both routes.
    #[allow(clippy::result_large_err)]
    fn parse_penalty(
        parsed: &serde_json::Value,
        field: &'static str,
    ) -> Result<Option<f64>, Response> {
        match parsed.get(field) {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(v) => match v.as_f64() {
                Some(f) if f.is_finite() && (-2.0..=2.0).contains(&f) => Ok(Some(f)),
                _ => Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        format!("'{field}' must be a number in [-2.0, 2.0]"),
                        oai_type::INVALID_REQUEST,
                        Some(field),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response()),
            },
        }
    }
    let frequency_penalty = parse_penalty(parsed, "frequency_penalty")?;
    let presence_penalty = parse_penalty(parsed, "presence_penalty")?;
    let grammar = match parsed.get("grammar") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match crate::handlers::grammar::parse_grammar(v) {
            crate::handlers::grammar::GrammarParseResult::Ok(g) => Some(g),
            crate::handlers::grammar::GrammarParseResult::Err(resp) => return Err(resp),
        },
    };
    let routing_key = parse_optional_string_field(parsed.get("routing_key"), "routing_key")?
        .filter(|value| !value.is_empty());
    let prompt_cache_key =
        parse_optional_string_field(parsed.get("prompt_cache_key"), "prompt_cache_key")?
            .filter(|value| !value.is_empty());
    // Privacy contract: `safety_identifier` is parsed and
    // immediately discarded — never placed on the JetStream wire,
    // never logged with its raw value. The trace log records only
    // its presence so we can confirm at runtime that clients are
    // sending it without exposing the value itself.
    let safety_identifier =
        parse_optional_string_field(parsed.get("safety_identifier"), "safety_identifier")?;
    if safety_identifier.is_some() {
        tracing::trace!("safety_identifier acknowledged and dropped (JSON)");
    }

    parse_generate_options_field(parsed.get("options"))?;

    // Native generate keeps sampler controls that have faithful native
    // semantics. Multi-candidate / best-of controls remain compatibility-only
    // until the native response types can represent every candidate.
    let seed = parse_seed_field(parsed.get("seed"))?;
    let logit_bias = parse_logit_bias_field(parsed.get("logit_bias"))?;
    let lora_adapter = parse_lora_adapter_field(parsed.get("lora_adapter"))?;

    // ``stream`` parsing is duplicated with :func:`stream_flag_from_body`
    // (which the SSE branch in ``queue_mode_proxy`` consults). Parsing it
    // here also gates logprobs, whose native shape exists only on SSE.
    let stream = match parsed.get("stream") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(_) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'stream' must be a boolean".to_string(),
                    oai_type::INVALID_REQUEST,
                    Some("stream"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
    };
    // Strict accept-list. Anything outside the supported set
    // surfaces as ``400 unsupported_field`` (A's discipline) so SDK
    // typos / unknown future knobs fail fast instead of being
    // silently dropped. Tool-calling fields (``tools`` /
    // ``tool_choice`` / ``parallel_tool_calls``) stay chat-only and
    // are rejected here.
    if let Some(obj) = parsed.as_object() {
        for key in obj.keys() {
            if !GENERATE_ACCEPTED_FIELDS.contains(&key.as_str()) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        format!("'{}' is not supported by this endpoint", shown_model(key)),
                        oai_type::INVALID_REQUEST,
                        Some(shown_model(key).as_str()),
                        oai_code::UNSUPPORTED_FIELD,
                    )),
                )
                    .into_response());
            }
        }
    }

    for field in ["logprobs", "top_logprobs"] {
        if !stream && parsed.get(field).is_some_and(|value| !value.is_null()) {
            return Err(sampler_bad_request(
                format!("'{field}' is supported only with 'stream: true' on the native endpoint"),
                field,
                oai_code::UNSUPPORTED_FIELD,
            ));
        }
    }
    let logprobs = parse_logprobs_field(parsed.get("logprobs"))?;
    let top_logprobs = parse_top_logprobs_field(parsed.get("top_logprobs"))?;
    check_logprobs_consistency(logprobs, top_logprobs)?;

    let input = match images {
        Some(images) => publisher::GenerateInput::Messages {
            messages: vec![publisher::ChatMessage {
                role: "user".to_string(),
                content: prompt,
                tool_calls: None,
                tool_call_id: None,
                images: Some(images),
                content_parts: None,
                videos: None,
            }],
        },
        None => publisher::GenerateInput::Prompt { prompt },
    };
    Ok(Some(publisher::GenerateParams {
        input,
        max_new_tokens,
        temperature,
        top_p,
        stop,
        frequency_penalty,
        presence_penalty,
        // top_k / repetition_penalty / min_tokens / chat_template_kwargs
        // are exposed only via the chat route today; SIE-native
        // /v1/generate stays a thin prompt wrapper and ignores them.
        top_k: None,
        repetition_penalty: None,
        min_tokens: None,
        chat_template_kwargs: None,
        grammar,
        // The native route is a thin wrapper over the caller's prompt: a
        // grammar constrains decoding but is not written into the prompt.
        schema_in_prompt: Some(false),
        routing_key,
        prompt_cache_key,
        // OpenAI tool-calling fields are exposed only via the chat
        // route — SIE-native /v1/generate stays a thin wrapper over
        // the raw prompt API.
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        seed,
        logit_bias,
        logprobs,
        top_logprobs,
        n: None,
        best_of: None,
        stream,
        lora_adapter,
        include_reasoning: None,
        reasoning_effort: None,
        native_prompt: Some(true),
    }))
}

#[allow(clippy::result_large_err)]
fn work_params_from_rmpv(
    parsed: &[(rmpv::Value, rmpv::Value)],
    endpoint: &str,
) -> Result<publisher::WorkParams, QueueParseError> {
    if endpoint == "score" {
        validate_score_grammar_rmpv(parsed)?;
        crate::handlers::lora::validate_options_rmpv(rmpv_map_get(parsed, "options"))?;
        return Ok(publisher::WorkParams {
            require_execution_authority_v1: false,
            output_types: None,
            instruction: score_instruction_from_rmpv(parsed),
            is_query: false,
            options: rmpv_map_get(parsed, "options").map(rmpv_to_json_owned),
            labels: None,
            output_schema: None,
            query_item: Some(
                rmpv_map_get(parsed, "query")
                    .cloned()
                    .unwrap_or_else(|| rmpv::Value::Map(Vec::new())),
            ),
            generate: None,
            routing_key: None,
            prompt_cache_key: None,
            fallback_reason: None,
            numerical_admission_sha256: None,
        });
    }

    if endpoint == "generate" {
        return Ok(publisher::WorkParams {
            require_execution_authority_v1: false,
            options: parse_generate_options_field(
                rmpv_map_get(parsed, "options")
                    .map(rmpv_to_json_owned)
                    .as_ref(),
            )
            .map_err(QueueParseError::PreBuilt)?,
            generate: generate_params_from_rmpv(parsed).map_err(QueueParseError::PreBuilt)?,
            ..Default::default()
        });
    }

    // For `encode`/`extract`, match ``sie_server`` / msgspec: tuning fields live
    // only under the ``params`` object (no top-level merge).
    if endpoint == "extract" {
        validate_extract_params(rmpv_map_get(parsed, "params"))?;
    }
    let nested = rmpv_map_get(parsed, "params").and_then(|v| match v {
        rmpv::Value::Map(m) => Some(m.as_slice()),
        _ => None,
    });
    let field = |key: &str| -> Option<&rmpv::Value> { nested.and_then(|m| rmpv_map_get(m, key)) };
    let options_rmpv = field("options");
    crate::handlers::lora::validate_options_rmpv(options_rmpv)?;
    let options = if endpoint == "encode" {
        encode_options_with_output_dtype(
            options_rmpv.map(rmpv_to_json_owned),
            field("output_dtype").map(rmpv_to_json_owned),
        )
    } else {
        options_rmpv.map(rmpv_to_json_owned)
    };
    let is_query = field("is_query")
        .and_then(rmpv_as_bool)
        .or_else(|| {
            options_rmpv
                .and_then(|v| match v {
                    rmpv::Value::Map(m) => rmpv_map_get(m, "is_query"),
                    _ => None,
                })
                .and_then(rmpv_as_bool)
        })
        .unwrap_or(false);

    Ok(publisher::WorkParams {
        require_execution_authority_v1: false,
        output_types: field("output_types").and_then(rmpv_string_array),
        instruction: field("instruction").and_then(rmpv_as_str).map(String::from),
        is_query,
        options,
        labels: field("labels").and_then(rmpv_string_array),
        output_schema: field("output_schema").map(rmpv_to_json_owned),
        query_item: None,
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    })
}

#[allow(clippy::result_large_err)]
pub(super) fn generate_params_from_rmpv(
    parsed: &[(rmpv::Value, rmpv::Value)],
) -> Result<Option<publisher::GenerateParams>, Response> {
    let validation_response = |(message, parameter): (String, String)| {
        sampler_bad_request(message, &parameter, oai_code::INVALID_REQUEST)
    };
    validate_generate_rmpv_map_keys(parsed, "").map_err(validation_response)?;
    for (key, value) in parsed {
        let rmpv::Value::String(key) = key else {
            unreachable!("top-level generate map keys were validated above")
        };
        validate_generate_rmpv_json_value(
            value,
            &shown_model(
                key.as_str()
                    .expect("top-level generate key UTF-8 was validated above"),
            ),
        )
        .map_err(validation_response)?;
    }

    let prompt = match rmpv_map_get(parsed, "prompt") {
        None | Some(rmpv::Value::Nil) => return Ok(None),
        Some(rmpv::Value::String(prompt)) if prompt.as_str().is_some_and(|p| !p.is_empty()) => {
            prompt.as_str().expect("checked above").to_string()
        }
        Some(rmpv::Value::String(_)) => return Ok(None),
        Some(_) => {
            return Err(sampler_bad_request(
                "'prompt' must be a string".to_string(),
                "prompt",
                oai_code::INVALID_REQUEST,
            ))
        }
    };
    let images = parse_native_generate_images(
        rmpv_map_get(parsed, "images")
            .map(rmpv_to_json_owned)
            .as_ref(),
    )?;
    // Mirror the JSON path's granular error attribution so SDKs that
    // branch on `error.param` see the same field name whether the
    // wire format is JSON or msgpack.
    let max_new_tokens = match rmpv_map_get(parsed, "max_new_tokens") {
        None | Some(rmpv::Value::Nil) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'max_new_tokens' is required".to_string(),
                    oai_type::INVALID_REQUEST,
                    Some("max_new_tokens"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response())
        }
        Some(v) => match v {
            rmpv::Value::Integer(i) => match i.as_u64().and_then(|n| u32::try_from(n).ok()) {
                Some(n) => n,
                None => {
                    return Err((
                        StatusCode::BAD_REQUEST,
                        Json(json_openai_error(
                            "'max_new_tokens' must be a positive integer fitting in u32"
                                .to_string(),
                            oai_type::INVALID_REQUEST,
                            Some("max_new_tokens"),
                            oai_code::INVALID_REQUEST,
                        )),
                    )
                        .into_response())
                }
            },
            _ => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        "'max_new_tokens' must be an integer".to_string(),
                        oai_type::INVALID_REQUEST,
                        Some("max_new_tokens"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response())
            }
        },
    };
    if max_new_tokens == 0 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                "'max_new_tokens' must be > 0".to_string(),
                oai_type::INVALID_REQUEST,
                Some("max_new_tokens"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response());
    }
    let parse_number = |field: &str| -> Result<Option<f64>, Response> {
        match rmpv_map_get(parsed, field) {
            None | Some(rmpv::Value::Nil) => Ok(None),
            Some(rmpv::Value::F32(value)) => Ok(Some(*value as f64)),
            Some(rmpv::Value::F64(value)) => Ok(Some(*value)),
            Some(rmpv::Value::Integer(value)) => value.as_f64().map(Some).ok_or_else(|| {
                sampler_bad_request(
                    format!("'{field}' must be a number"),
                    field,
                    oai_code::INVALID_REQUEST,
                )
            }),
            Some(_) => Err(sampler_bad_request(
                format!("'{field}' must be a number"),
                field,
                oai_code::INVALID_REQUEST,
            )),
        }
    };
    let temperature = match parse_number("temperature")? {
        None => None,
        Some(f) if f.is_finite() && f >= 0.0 && f <= f32::MAX as f64 => Some(f as f32),
        Some(_) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'temperature' must be a finite number >= 0",
                    oai_type::INVALID_REQUEST,
                    Some("temperature"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
    };
    let top_p = match parse_number("top_p")? {
        None => None,
        Some(f) if f.is_finite() && f > 0.0 && f <= 1.0 => Some(f as f32),
        Some(_) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'top_p' must be in (0, 1]",
                    oai_type::INVALID_REQUEST,
                    Some("top_p"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
    };
    // Accept ``stop`` as a string OR array of strings and reject a
    // non-string scalar / non-string array entry with the same 400 as
    // the chat + JSON paths. The prior ``rmpv_string_array`` accepted
    // arrays only (silently dropping a string ``stop``) and
    // ``filter_map``-ed non-string entries away silently. Bridge the
    // rmpv branch to ``serde_json`` once (``stop`` is tiny — a handful
    // of short strings — so the conversion cost is negligible) and reuse
    // the shared ``parse_json_stop`` so all three routes stay in
    // lockstep.
    let stop = match rmpv_map_get(parsed, "stop") {
        None | Some(rmpv::Value::Nil) => None,
        Some(v) => parse_json_stop(Some(&rmpv_to_json_owned(v)))?,
    };
    // Penalty parsing mirrors the JSON twin: validate in
    // ``[-2.0, 2.0]``, absent / nil → ``None`` (worker default). Out-
    // of-range surfaces the same 400 envelope as the JSON path.
    #[allow(clippy::result_large_err)]
    fn rmpv_parse_penalty(
        parsed: &[(rmpv::Value, rmpv::Value)],
        field: &'static str,
    ) -> Result<Option<f64>, Response> {
        let val = match rmpv_map_get(parsed, field) {
            None | Some(rmpv::Value::Nil) => return Ok(None),
            Some(v) => v,
        };
        let f = match val {
            rmpv::Value::F32(f) => Some(*f as f64),
            rmpv::Value::F64(f) => Some(*f),
            rmpv::Value::Integer(i) => i.as_f64(),
            _ => None,
        };
        match f {
            Some(f) if f.is_finite() && (-2.0..=2.0).contains(&f) => Ok(Some(f)),
            _ => Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    format!("'{field}' must be a number in [-2.0, 2.0]"),
                    oai_type::INVALID_REQUEST,
                    Some(field),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response()),
        }
    }
    let frequency_penalty = rmpv_parse_penalty(parsed, "frequency_penalty")?;
    let presence_penalty = rmpv_parse_penalty(parsed, "presence_penalty")?;
    // Msgpack twin of the JSON ``grammar`` field. Convert
    // the rmpv branch to ``serde_json`` once so we can reuse the
    // gateway's shared :func:`grammar::parse_grammar` (which is
    // serde_json-shaped — JSON has no binary/ext types so the
    // conversion is lossless for grammar payloads).
    let grammar = match rmpv_map_get(parsed, "grammar") {
        None | Some(rmpv::Value::Nil) => None,
        Some(v) => {
            let as_json = rmpv_to_json_owned(v);
            match crate::handlers::grammar::parse_grammar(&as_json) {
                crate::handlers::grammar::GrammarParseResult::Ok(g) => Some(g),
                crate::handlers::grammar::GrammarParseResult::Err(resp) => return Err(resp),
            }
        }
    };
    let bridge = |field: &str| rmpv_map_get(parsed, field).map(rmpv_to_json_owned);
    let routing_key = parse_optional_string_field(bridge("routing_key").as_ref(), "routing_key")?
        .filter(|value| !value.is_empty());
    let prompt_cache_key =
        parse_optional_string_field(bridge("prompt_cache_key").as_ref(), "prompt_cache_key")?
            .filter(|value| !value.is_empty());
    // See `generate_params_from_json` — same privacy contract for
    // msgpack ingress. We intentionally do **not** thread the field
    // into `WorkParams`/`WorkItem`.
    let safety_identifier =
        parse_optional_string_field(bridge("safety_identifier").as_ref(), "safety_identifier")?;
    if safety_identifier.is_some() {
        tracing::trace!("safety_identifier acknowledged and dropped (msgpack)");
    }

    parse_generate_options_field(bridge("options").as_ref())?;

    // Bridge each msgpack sampler field through to JSON once so
    // we can reuse the pure-function helpers shared with the JSON
    // parser (no per-format duplication of range / cross-field
    // checks). Each field is tiny (scalar / short map) so the
    // conversion cost is negligible.
    let seed = parse_rmpv_seed_field(rmpv_map_get(parsed, "seed"))?;
    let logit_bias = parse_logit_bias_field(bridge("logit_bias").as_ref())?;
    let lora_adapter = parse_lora_adapter_field(bridge("lora_adapter").as_ref())?;

    let stream = match rmpv_map_get(parsed, "stream") {
        None | Some(rmpv::Value::Nil) => false,
        Some(rmpv::Value::Boolean(b)) => *b,
        Some(_) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'stream' must be a boolean".to_string(),
                    oai_type::INVALID_REQUEST,
                    Some("stream"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
    };
    // Strict accept-list — map keys are already proven unique UTF-8 strings.
    for (k, _) in parsed.iter() {
        let rmpv::Value::String(key) = k else {
            unreachable!("generate map keys were validated above")
        };
        let key = key
            .as_str()
            .expect("generate map key UTF-8 was validated above");
        if !GENERATE_ACCEPTED_FIELDS.contains(&key) {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    format!("'{}' is not supported by this endpoint", shown_model(key)),
                    oai_type::INVALID_REQUEST,
                    Some(shown_model(key).as_str()),
                    oai_code::UNSUPPORTED_FIELD,
                )),
            )
                .into_response());
        }
    }

    for field in ["logprobs", "top_logprobs"] {
        if !stream
            && rmpv_map_get(parsed, field).is_some_and(|value| !matches!(value, rmpv::Value::Nil))
        {
            return Err(sampler_bad_request(
                format!("'{field}' is supported only with 'stream: true' on the native endpoint"),
                field,
                oai_code::UNSUPPORTED_FIELD,
            ));
        }
    }
    let logprobs = parse_logprobs_field(bridge("logprobs").as_ref())?;
    let top_logprobs = parse_top_logprobs_field(bridge("top_logprobs").as_ref())?;
    check_logprobs_consistency(logprobs, top_logprobs)?;

    let input = match images {
        Some(images) => publisher::GenerateInput::Messages {
            messages: vec![publisher::ChatMessage {
                role: "user".to_string(),
                content: prompt,
                tool_calls: None,
                tool_call_id: None,
                images: Some(images),
                content_parts: None,
                videos: None,
            }],
        },
        None => publisher::GenerateInput::Prompt { prompt },
    };
    Ok(Some(publisher::GenerateParams {
        input,
        max_new_tokens,
        temperature,
        top_p,
        stop,
        frequency_penalty,
        presence_penalty,
        // top_k / repetition_penalty / min_tokens / chat_template_kwargs
        // are exposed only via the chat route today; SIE-native
        // /v1/generate stays a thin prompt wrapper and ignores them.
        top_k: None,
        repetition_penalty: None,
        min_tokens: None,
        chat_template_kwargs: None,
        grammar,
        // The native route is a thin wrapper over the caller's prompt: a
        // grammar constrains decoding but is not written into the prompt.
        schema_in_prompt: Some(false),
        routing_key,
        prompt_cache_key,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        seed,
        logit_bias,
        logprobs,
        top_logprobs,
        n: None,
        best_of: None,
        stream,
        lora_adapter,
        include_reasoning: None,
        reasoning_effort: None,
        native_prompt: Some(true),
    }))
}

/// Convert a native JSON item to `rmpv::Value`, preserving the media bytes
/// contract before the item is published to workers as msgpack.
fn json_item_to_rmpv(value: serde_json::Value) -> Result<rmpv::Value, String> {
    let mut value = json_to_rmpv(value);
    decode_native_media_fields(&mut value)?;
    Ok(value)
}

fn decode_native_media_fields(item: &mut rmpv::Value) -> Result<(), String> {
    let rmpv::Value::Map(entries) = item else {
        return Ok(());
    };

    for (key, value) in entries {
        let Some(key) = rmpv_key_str(key) else {
            continue;
        };
        match key {
            "images" | "documents" => decode_native_media_array(value, key)?,
            "audio" | "video" | "document" => decode_native_media_object(value, key)?,
            _ => {}
        }
    }
    Ok(())
}

fn decode_native_media_array(value: &mut rmpv::Value, field: &str) -> Result<(), String> {
    let rmpv::Value::Array(items) = value else {
        return Ok(());
    };

    for (index, item) in items.iter_mut().enumerate() {
        decode_native_media_object_data(item, &format!("{field}[{index}].data"))?;
    }
    Ok(())
}

fn decode_native_media_object(value: &mut rmpv::Value, field: &str) -> Result<(), String> {
    decode_native_media_object_data(value, &format!("{field}.data"))
}

fn decode_native_media_object_data(value: &mut rmpv::Value, path: &str) -> Result<(), String> {
    let rmpv::Value::Map(entries) = value else {
        return Ok(());
    };

    let Some((_, data_value)) = entries
        .iter_mut()
        .find(|(key, _)| rmpv_key_str(key) == Some("data"))
    else {
        return Ok(());
    };

    let rmpv::Value::String(data) = data_value else {
        return Ok(());
    };
    let data = data
        .as_str()
        .ok_or_else(|| format!("{path} must be UTF-8 base64"))?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|e| format!("invalid base64 in {path}: {e}"))?;
    *data_value = rmpv::Value::Binary(bytes);
    Ok(())
}

fn rmpv_key_str(value: &rmpv::Value) -> Option<&str> {
    match value {
        rmpv::Value::String(s) => s.as_str(),
        _ => None,
    }
}

/// One-shot generic conversion from `serde_json::Value` to `rmpv::Value`.
/// Used for the JSON request-body path: workers all speak msgpack, so
/// we normalize to `rmpv` once at ingress and avoid having two item
/// representations flowing through the rest of the publisher.
/// JSON has no binary or ext types, so this generic conversion is lossless and cheap
/// (no per-byte blow-up like `rmpv_to_json` suffered in the opposite
/// direction).
pub(super) fn json_to_rmpv(value: serde_json::Value) -> rmpv::Value {
    match value {
        serde_json::Value::Null => rmpv::Value::Nil,
        serde_json::Value::Bool(b) => rmpv::Value::Boolean(b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                rmpv::Value::Integer(i.into())
            } else if let Some(u) = n.as_u64() {
                rmpv::Value::Integer(u.into())
            } else if let Some(f) = n.as_f64() {
                rmpv::Value::F64(f)
            } else {
                rmpv::Value::Nil
            }
        }
        serde_json::Value::String(s) => rmpv::Value::String(s.into()),
        serde_json::Value::Array(arr) => {
            rmpv::Value::Array(arr.into_iter().map(json_to_rmpv).collect())
        }
        serde_json::Value::Object(map) => rmpv::Value::Map(
            map.into_iter()
                .map(|(k, v)| (rmpv::Value::String(k.into()), json_to_rmpv(v)))
                .collect(),
        ),
    }
}

/// Maximum number of entries in a ``logit_bias`` map. Mirrors the cap
/// enforced inline by :func:`chat_params_from_json` so the two routes
/// share an identical DoS-prevention budget.
const MAX_LOGIT_BIAS_KEYS_GENERATE: usize = 1024;

/// Shared OpenAI-shaped 400 builder for the pure-function sampler
/// helpers below. Returns a fully-rendered ``Response`` so callers can
/// short-circuit with ``?``.
fn sampler_bad_request(message: String, param: &str, code: &'static str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json_openai_error(
            message,
            oai_type::INVALID_REQUEST,
            Some(param),
            code,
        )),
    )
        .into_response()
}

/// Parse OpenAI ``seed`` as a signed 64-bit per-request sampling seed.
/// ``null`` / absent → ``Ok(None)``. Values outside the signed 64-bit range
/// and non-integers reject with 400 ``invalid_request``.
///
/// Shared by every generation route so validation and wire semantics cannot
/// drift between the OpenAI-compatible and SIE-native surfaces.
#[allow(clippy::result_large_err)]
pub(super) fn parse_seed_field(value: Option<&serde_json::Value>) -> Result<Option<i64>, Response> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => v.as_i64().map(Some).ok_or_else(|| {
            sampler_bad_request(
                "'seed' must be a signed 64-bit integer".to_string(),
                "seed",
                oai_code::INVALID_REQUEST,
            )
        }),
    }
}

/// Msgpack twin of [`parse_seed_field`]. Parse the native value directly so
/// non-JSON msgpack scalars (notably NaN / infinity and unsigned integers
/// above ``i64::MAX``) cannot be collapsed to ``null`` by the JSON bridge.
#[allow(clippy::result_large_err)]
fn parse_rmpv_seed_field(value: Option<&rmpv::Value>) -> Result<Option<i64>, Response> {
    match value {
        None | Some(rmpv::Value::Nil) => Ok(None),
        Some(rmpv::Value::Integer(value)) => value.as_i64().map(Some).ok_or_else(|| {
            sampler_bad_request(
                "'seed' must be a signed 64-bit integer".to_string(),
                "seed",
                oai_code::INVALID_REQUEST,
            )
        }),
        Some(_) => Err(sampler_bad_request(
            "'seed' must be a signed 64-bit integer".to_string(),
            "seed",
            oai_code::INVALID_REQUEST,
        )),
    }
}

/// Parse OpenAI ``logprobs``: a boolean opting into per-token log-
/// probabilities. ``null`` / absent → ``Ok(None)``. Anything else
/// (including strings like ``"true"``) → 400 ``invalid_request``.
#[allow(clippy::result_large_err)]
fn parse_logprobs_field(value: Option<&serde_json::Value>) -> Result<Option<bool>, Response> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(sampler_bad_request(
            "'logprobs' must be a boolean".to_string(),
            "logprobs",
            oai_code::INVALID_REQUEST,
        )),
    }
}

/// Parse OpenAI ``top_logprobs``: number of alternates per position.
/// Range ``[0, 20]`` per OpenAI spec. Non-integer / out-of-range → 400.
#[allow(clippy::result_large_err)]
fn parse_top_logprobs_field(value: Option<&serde_json::Value>) -> Result<Option<u32>, Response> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => match v.as_u64() {
            Some(n) if n <= 20 => Ok(Some(n as u32)),
            _ => Err(sampler_bad_request(
                "'top_logprobs' must be an integer in [0, 20]".to_string(),
                "top_logprobs",
                oai_code::INVALID_REQUEST,
            )),
        },
    }
}

/// Cross-field rule: ``top_logprobs > 0`` requires ``logprobs: true``.
/// OpenAI rejects this combination (``logprobs: false`` with non-zero
/// ``top_logprobs``) so we mirror the same 400. Callers pass the
/// already-parsed values so this stays a pure function.
#[allow(clippy::result_large_err)]
fn check_logprobs_consistency(
    logprobs: Option<bool>,
    top_logprobs: Option<u32>,
) -> Result<(), Response> {
    if matches!(top_logprobs, Some(n) if n > 0) && !matches!(logprobs, Some(true)) {
        return Err(sampler_bad_request(
            "'top_logprobs' requires 'logprobs: true'".to_string(),
            "top_logprobs",
            oai_code::INVALID_REQUEST,
        ));
    }
    Ok(())
}

/// Parse OpenAI ``logit_bias``: ``{token_id: bias_float}`` map. Gateway
/// caps the map size (DoS) and per-value range (sampler safety).
///
/// Mirrors :func:`chat_params_from_json`'s inline parser (line ~2940) —
/// same caps, same error envelopes. An empty map collapses to
/// ``Ok(None)`` matching the chat path's behaviour.
#[allow(clippy::result_large_err)]
fn parse_logit_bias_field(
    value: Option<&serde_json::Value>,
) -> Result<Option<std::collections::BTreeMap<String, f64>>, Response> {
    let Some(v) = value else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let Some(map) = v.as_object() else {
        return Err(sampler_bad_request(
            "'logit_bias' must be an object".to_string(),
            "logit_bias",
            oai_code::INVALID_REQUEST,
        ));
    };
    if map.len() > MAX_LOGIT_BIAS_KEYS_GENERATE {
        return Err(sampler_bad_request(
            format!("'logit_bias' has too many entries (max {MAX_LOGIT_BIAS_KEYS_GENERATE})"),
            "logit_bias",
            oai_code::INVALID_REQUEST,
        ));
    }
    let mut out = std::collections::BTreeMap::new();
    for (k, val) in map.iter() {
        if k.parse::<i64>().is_err() {
            return Err(sampler_bad_request(
                format!(
                    "'logit_bias' keys must be token-id integers as strings (got {:?})",
                    shown_model(k)
                ),
                "logit_bias",
                oai_code::INVALID_REQUEST,
            ));
        }
        let f = val.as_f64().filter(|f| f.is_finite());
        let Some(f) = f else {
            return Err(sampler_bad_request(
                "'logit_bias' values must be finite numbers".to_string(),
                "logit_bias",
                oai_code::INVALID_REQUEST,
            ));
        };
        if !(-100.0..=100.0).contains(&f) {
            return Err(sampler_bad_request(
                "'logit_bias' values must be in [-100.0, 100.0]".to_string(),
                "logit_bias",
                oai_code::INVALID_REQUEST,
            ));
        }
        out.insert(k.clone(), f);
    }
    if out.is_empty() {
        Ok(None)
    } else {
        Ok(Some(out))
    }
}

#[allow(clippy::result_large_err)]
fn parse_optional_string_field(
    value: Option<&serde_json::Value>,
    field: &'static str,
) -> Result<Option<String>, Response> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(sampler_bad_request(
            format!("'{field}' must be a string"),
            field,
            oai_code::INVALID_REQUEST,
        )),
    }
}

#[allow(clippy::result_large_err)]
fn validate_generate_options_map(
    options: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), Response> {
    const ACCEPTED: &[&str] = &[
        "default_sampling",
        "stop_tokens",
        "first_chunk_timeout_s",
        "inter_chunk_timeout_s",
        "overall_timeout_s",
    ];
    for key in options.keys() {
        if !ACCEPTED.contains(&key.as_str()) {
            let field = format!("options.{}", shown_model(key));
            return Err(sampler_bad_request(
                format!("'{field}' is not supported by this endpoint"),
                &field,
                oai_code::UNSUPPORTED_FIELD,
            ));
        }
    }

    if let Some(value) = options.get("default_sampling") {
        let sampling = match value {
            serde_json::Value::Object(sampling) => sampling,
            _ => {
                return Err(sampler_bad_request(
                    "'options.default_sampling' must be an object".to_string(),
                    "options.default_sampling",
                    oai_code::INVALID_REQUEST,
                ));
            }
        };
        const SAMPLERS: &[&str] = &[
            "temperature",
            "top_p",
            "presence_penalty",
            "top_k",
            "min_new_tokens",
        ];
        for (key, value) in sampling {
            let field = format!("options.default_sampling.{}", shown_model(key));
            if !SAMPLERS.contains(&key.as_str()) {
                return Err(sampler_bad_request(
                    format!("'{field}' is not supported"),
                    &field,
                    oai_code::UNSUPPORTED_FIELD,
                ));
            }
            let valid = match key.as_str() {
                "temperature" => value
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && value >= 0.0),
                "top_p" => value
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && value > 0.0 && value <= 1.0),
                "presence_penalty" => value
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && (-2.0..=2.0).contains(&value)),
                "top_k" => value.as_u64().is_some_and(|value| value >= 1),
                "min_new_tokens" => value.as_u64().is_some(),
                _ => unreachable!("sampling key was checked above"),
            };
            if !valid {
                return Err(sampler_bad_request(
                    format!("'{field}' has an invalid value"),
                    &field,
                    oai_code::INVALID_REQUEST,
                ));
            }
        }
    }

    if let Some(value) = options.get("stop_tokens") {
        let valid = value.as_array().is_some_and(|values| {
            values
                .iter()
                .all(|value| value.as_str().is_some_and(|value| !value.is_empty()))
        });
        if !valid {
            return Err(sampler_bad_request(
                "'options.stop_tokens' must be an array of non-empty strings".to_string(),
                "options.stop_tokens",
                oai_code::INVALID_REQUEST,
            ));
        }
    }

    for key in [
        "first_chunk_timeout_s",
        "inter_chunk_timeout_s",
        "overall_timeout_s",
    ] {
        if let Some(value) = options.get(key) {
            let field = format!("options.{key}");
            let Some(seconds) = value
                .as_f64()
                .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            else {
                return Err(sampler_bad_request(
                    format!("'{field}' must be a positive number"),
                    &field,
                    oai_code::INVALID_REQUEST,
                ));
            };
            if Duration::try_from_secs_f64(seconds).is_err() {
                return Err(sampler_bad_request(
                    format!("'{field}' must be less than 2^64 seconds"),
                    &field,
                    oai_code::INVALID_REQUEST,
                ));
            }
        }
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn parse_generate_options_field(
    value: Option<&serde_json::Value>,
) -> Result<Option<serde_json::Value>, Response> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(options) = value.as_object() else {
        return Err(sampler_bad_request(
            "'options' must be an object".to_string(),
            "options",
            oai_code::INVALID_REQUEST,
        ));
    };

    let mut options = options.clone();
    match options.remove("profile") {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::String(profile)) if profile == "default" => {}
        Some(serde_json::Value::String(profile)) => {
            return Err(sampler_bad_request(
                format!(
                    "non-default options.profile '{}' cannot select a routed model variant; use the 'model:profile' identity",
                    shown_model(&profile)
                ),
                "options.profile",
                oai_code::INVALID_REQUEST,
            ));
        }
        Some(_) => {
            return Err(sampler_bad_request(
                "'options.profile' must be a string".to_string(),
                "options.profile",
                oai_code::INVALID_REQUEST,
            ));
        }
    }
    validate_generate_options_map(&options)?;
    Ok(Some(serde_json::Value::Object(options)))
}

/// Parse SIE-extension ``lora_adapter``: optional served-name. The
/// gateway only enforces "non-empty string" here; cross-checking
/// against the model's advertised adapters happens after model
/// resolution in :func:`queue_mode_proxy` (mirrors chat's gate at
/// line ~4110).
#[allow(clippy::result_large_err)]
fn parse_lora_adapter_field(value: Option<&serde_json::Value>) -> Result<Option<String>, Response> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) if !s.is_empty() => Ok(Some(s.clone())),
        Some(_) => Err(sampler_bad_request(
            "'lora_adapter' must be a non-empty string".to_string(),
            "lora_adapter",
            oai_code::INVALID_REQUEST,
        )),
    }
}

/// Accept-list of top-level keys recognised on ``/v1/generate``. Any
/// key outside this set surfaces as ``400 unsupported_field`` per A's
/// strict allow-list discipline (M8) — the same pattern as chat's
/// ``ACCEPTED`` block at line ~3170.
///
/// Native generate intentionally remains single-candidate. Compatibility
/// fields whose output cannot be represented by the native response
/// (``n`` / ``best_of`` / ``stream_options``) stay on the OpenAI adapters.
pub(crate) const GENERATE_ACCEPTED_FIELDS: &[&str] = &[
    "prompt",
    "images",
    "max_new_tokens",
    "temperature",
    "top_p",
    "stop",
    "frequency_penalty",
    "presence_penalty",
    "grammar",
    "routing_key",
    "prompt_cache_key",
    "safety_identifier",
    "seed",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "lora_adapter",
    "options",
    "stream",
];

/// Parse the SIE-native JSON image envelope used by ``/v1/generate``.
///
/// The gateway never fetches URLs. Each entry is an exact
/// ``{data: <standard-base64>, format?: <short token>}`` object and remains
/// base64 on the generate work wire so it can round-trip through the
/// sidecar's ``serde_json::Value`` representation.
#[allow(clippy::result_large_err)]
fn parse_native_generate_images(
    value: Option<&serde_json::Value>,
) -> Result<Option<Vec<publisher::ChatImage>>, Response> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(entries) = value.as_array() else {
        return Err(sampler_bad_request(
            "'images' must be a non-empty array".to_string(),
            "images",
            oai_code::INVALID_REQUEST,
        ));
    };
    if entries.is_empty() || entries.len() > MAX_GENERATE_IMAGES {
        return Err(sampler_bad_request(
            format!("'images' must contain between 1 and {MAX_GENERATE_IMAGES} entries"),
            "images",
            oai_code::INVALID_REQUEST,
        ));
    }
    let mut images = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let param = format!("images[{index}]");
        let Some(object) = entry.as_object() else {
            return Err(sampler_bad_request(
                format!("'{param}' must be an object"),
                &param,
                oai_code::INVALID_REQUEST,
            ));
        };
        if let Some(unknown) = object
            .keys()
            .find(|key| !matches!(key.as_str(), "data" | "format"))
        {
            let unknown_param = format!("{param}.{}", shown_model(unknown));
            return Err(sampler_bad_request(
                format!("'{unknown_param}' is not supported"),
                &unknown_param,
                oai_code::UNSUPPORTED_FIELD,
            ));
        }
        let data_param = format!("{param}.data");
        let Some(data) = object.get("data").and_then(serde_json::Value::as_str) else {
            return Err(sampler_bad_request(
                format!("'{data_param}' must be a non-empty base64 string"),
                &data_param,
                oai_code::INVALID_REQUEST,
            ));
        };
        if !native_generate_image_encoded_size_allowed(data.len()) {
            return Err(sampler_bad_request(
                format!(
                    "'{data_param}' must decode to between 1 byte and {MAX_GENERATE_IMAGE_BYTES} bytes"
                ),
                &data_param,
                oai_code::INVALID_REQUEST,
            ));
        }
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|_| {
                sampler_bad_request(
                    format!("'{data_param}' must be valid standard base64"),
                    &data_param,
                    oai_code::INVALID_REQUEST,
                )
            })?;
        if decoded.is_empty() || decoded.len() > MAX_GENERATE_IMAGE_BYTES {
            return Err(sampler_bad_request(
                format!(
                    "'{data_param}' must decode to between 1 byte and {MAX_GENERATE_IMAGE_BYTES} bytes"
                ),
                &data_param,
                oai_code::INVALID_REQUEST,
            ));
        }
        let format = match object.get("format") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(format))
                if !format.is_empty()
                    && format.len() <= 32
                    && format.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'+' | b'-')
                    }) =>
            {
                Some(format.to_ascii_lowercase())
            }
            Some(_) => {
                let format_param = format!("{param}.format");
                return Err(sampler_bad_request(
                    format!("'{format_param}' must be a short media-format token"),
                    &format_param,
                    oai_code::INVALID_REQUEST,
                ));
            }
        };
        images.push(publisher::ChatImage {
            data: data.to_string(),
            format,
        });
    }
    Ok(Some(images))
}

pub(super) fn native_generate_image_encoded_size_allowed(length: usize) -> bool {
    (1..=MAX_GENERATE_IMAGE_BASE64_CHARS).contains(&length)
}

pub(super) fn generate_params_have_images(params: &publisher::GenerateParams) -> bool {
    matches!(
        &params.input,
        publisher::GenerateInput::Messages { messages }
            if messages.iter().any(|message| {
                message.images.as_ref().is_some_and(|images| !images.is_empty())
            })
    )
}

pub(super) fn native_generate_image_input_allowed(
    params: Option<&publisher::GenerateParams>,
    model_supports_vision_generation: bool,
) -> bool {
    !params.is_some_and(generate_params_have_images) || model_supports_vision_generation
}

#[cfg(test)]
mod echo_tests;
#[cfg(test)]
mod key_echo_tests;
