//! The JSON body of a typed request, with a bound on the parse error text a
//! refusal repeats.
//!
//! A typed body that does not parse is refused with the parser's own text.
//! Serde quotes a string it did not expect whole, as in
//! `invalid type: string "<value>"` or ``unknown variant `<value>` ``, and the
//! path before it names each map key that led to the error, so the text can
//! carry a caller value of any length. [`CappedJson`] refuses with axum's
//! status and text, cut after [`MAX_PARSE_ERROR_CHARS`] characters. The text
//! starts with the kind of failure and the path, which are kept.

use axum::extract::{FromRequest, Request};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::de::DeserializeOwned;

/// The most characters of a parse error text a refusal repeats. A longer
/// text is cut and ended with `…`.
pub(crate) const MAX_PARSE_ERROR_CHARS: usize = 256;

/// `text` cut after its first [`MAX_PARSE_ERROR_CHARS`] characters and ended
/// with `…`. A shorter text is returned whole. The cut counts characters, so
/// a multibyte character is never split.
pub(crate) fn shown_parse_error(text: &str) -> String {
    match text.char_indices().nth(MAX_PARSE_ERROR_CHARS) {
        None => text.to_string(),
        Some((end, _)) => format!("{}…", &text[..end]),
    }
}

/// [`Json`], refused with the same status and a cut text.
pub struct CappedJson<T>(pub T);

impl<T, S> FromRequest<S> for CappedJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(value)) => Ok(Self(value)),
            Err(rejection) => Err((
                rejection.status(),
                shown_parse_error(&rejection.body_text()),
            )
                .into_response()),
        }
    }
}

#[cfg(test)]
mod tests;
