//! `sie_gateway::handlers` and `sie_gateway::openapi`.

use std::collections::HashMap;

use sie_gateway::handlers::proxy::QueueParseError;
use sie_gateway::handlers::{
    audio, decisions, messages, models, moderations, proxy, responses, systemone,
};
use sie_gateway::openapi;

#[test]
fn paths_resolve() {
    let _ = audio::MAX_FORM_FIELDS;
    let _ = audio::MAX_MULTIPART_BYTES;
    let _ = audio::proxy_openai_transcription;
    let _ = decisions::proxy_decisions;
    let _ = messages::anthropic_error_envelope;
    let _ = messages::messages_dispatch_inputs;
    let _ = models::get_model;
    let _ = models::get_models;
    let _ = moderations::proxy_moderations;
    let _ = proxy::MAX_JSON_BODY_BYTES;
    let _ = proxy::MAX_NATIVE_REQUEST_BODY;
    let _ = QueueParseError::Generic;
    let _ = QueueParseError::PreBuilt;
    let _ = proxy::chat_completions_dispatch_inputs;
    let _ = proxy::compat_request_body_limit;
    let _ = proxy::completions_dispatch_inputs;
    let _ = proxy::decode_model_path;
    let _ = proxy::generation_timeout_config;
    let _ = proxy::is_length_limit_error;
    let _ = proxy::native_request_body_limit;
    let _ = proxy::openai_embeddings_encode_body;
    let _ = proxy::parse_queue_request;
    let _ = proxy::proxy_chat;
    let _ = proxy::proxy_completions;
    let _ = proxy::proxy_encode;
    let _ = proxy::proxy_extract;
    let _ = proxy::proxy_generate;
    let _ = proxy::proxy_rerank;
    let _ = |aliases: &HashMap<String, String>| {
        proxy::resolve_model_spec_with_aliases(aliases, "", |_| None)
    };
    let _ = proxy::responses_dispatch_inputs;
    let _ = proxy::route_grammar_to_profile;
    let _ = responses::proxy_responses;
    let _ = systemone::proxy_systemone;
    let _ = openapi::openapi_json;
}
