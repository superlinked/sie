//! The bound on a request path a refusal names, such as
//! `options.a.b[3]` or `response_format.json_schema.schema.properties.x`.
//! Each name in a path is already cut at 64 characters; this bounds how many
//! a deeply nested body can join.

/// The most characters of a path a refusal names. A longer path is cut and
/// marked with `…`.
pub(crate) const MAX_PATH_CHARS: usize = 256;

/// The path `join` builds from `path`, cut after its first
/// [`MAX_PATH_CHARS`] characters and ended with `…`. `None` when `path` is
/// already cut, so a walk past the bound reuses it and appends nothing.
pub(crate) fn extended_path(path: &str, join: impl FnOnce(&str) -> String) -> Option<String> {
    if path.chars().count() > MAX_PATH_CHARS {
        return None;
    }
    let joined = join(path);
    Some(match joined.char_indices().nth(MAX_PATH_CHARS) {
        None => joined,
        Some((end, _)) => format!("{}…", &joined[..end]),
    })
}

/// `path` with at most its last [`MAX_PATH_CHARS`] characters, after `…`
/// when it is cut, so the end that names the refused node is kept.
pub(crate) fn path_tail(path: &str) -> String {
    let count = path.chars().count();
    match path
        .char_indices()
        .nth(count.saturating_sub(MAX_PATH_CHARS))
    {
        Some((start, _)) if count > MAX_PATH_CHARS => format!("…{}", &path[start..]),
        _ => path.to_string(),
    }
}

#[cfg(test)]
mod tests;
