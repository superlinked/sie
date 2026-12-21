//! `composition::http_error`.

use sie_gateway::composition::http_error::{
    self, code, openai_code, openai_type, GatewayOwnedFault,
};

#[test]
fn paths_resolve() {
    let _ = GatewayOwnedFault::new;
    let _ = |code: &str| http_error::json_detail(code, "");
    let _ = |code: &str| http_error::json_detail_merge(code, "", Default::default());
    let _ = |message: &str| http_error::json_openai_error(message, "", None, "");
    let _ = http_error::openai_error_envelope;
    let _ = http_error::openai_error_from_detail_code;
    let _ = http_error::openai_error_response;
    let _ = [
        code::FORBIDDEN,
        code::INTERNAL_ERROR,
        code::INVALID_REQUEST,
        code::MODEL_NOT_FOUND,
        code::PAYLOAD_TOO_LARGE,
        code::QUEUE_UNAVAILABLE,
        code::UNAUTHORIZED,
    ];
    let _ = [
        openai_code::INVALID_REQUEST,
        openai_code::MODEL_NOT_FOUND,
        openai_code::PAYLOAD_TOO_LARGE,
        openai_code::PROVISIONING,
        openai_code::RATE_LIMIT_EXCEEDED,
        openai_code::TRANSPORT_FAILURE,
        openai_code::UNSUPPORTED_FIELD,
    ];
    let _ = [
        openai_type::INVALID_REQUEST,
        openai_type::MODEL_NOT_FOUND,
        openai_type::RATE_LIMIT,
        openai_type::SERVER_ERROR,
    ];
}
