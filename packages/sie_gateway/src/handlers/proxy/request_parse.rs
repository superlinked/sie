//! Queue request parsing: the JSON and MessagePack body decoders and the
//! field checks behind them.

use super::*;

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
