//! `composition::handlers`.

use std::collections::HashMap;

use sie_gateway::composition::handlers::{self, QueueParseError};

#[test]
fn paths_resolve() {
    let _ = handlers::MAX_FORM_FIELDS;
    let _ = handlers::MAX_MULTIPART_BYTES;
    let _ = handlers::proxy_openai_transcription;
    let _ = handlers::proxy_decisions;
    let _ = handlers::anthropic_error_envelope;
    let _ = handlers::messages_dispatch_inputs;
    let _ = handlers::get_model;
    let _ = handlers::get_models;
    let _ = handlers::proxy_moderations;
    let _ = handlers::MAX_JSON_BODY_BYTES;
    let _ = handlers::MAX_NATIVE_REQUEST_BODY;
    let _ = QueueParseError::Generic;
    let _ = QueueParseError::PreBuilt;
    let _ = handlers::chat_completions_dispatch_inputs;
    let _ = handlers::compat_request_body_limit;
    let _ = handlers::completions_dispatch_inputs;
    let _ = handlers::decode_model_path;
    let _ = handlers::generation_timeout_config;
    let _ = handlers::is_length_limit_error;
    let _ = handlers::native_request_body_limit;
    let _ = handlers::openai_embeddings_encode_body;
    let _ = handlers::parse_queue_request;
    let _ = handlers::proxy_chat;
    let _ = handlers::proxy_completions;
    let _ = handlers::proxy_encode;
    let _ = handlers::proxy_extract;
    let _ = handlers::proxy_generate;
    let _ = handlers::proxy_rerank;
    let _ = |aliases: &HashMap<String, String>| {
        handlers::resolve_model_spec_with_aliases(aliases, "", |_| None)
    };
    let _ = handlers::responses_dispatch_inputs;
    let _ = handlers::route_grammar_to_profile;
    let _ = handlers::proxy_responses;
    let _ = handlers::proxy_systemone;
    let _ = handlers::openapi_json;
}
