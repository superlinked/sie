//! Library target for the SIE gateway.
//!
//! Exposes the gateway's module tree as a library so a downstream
//! composition crate can reuse the HTTP router, registries, and the
//! [`queue::dispatch::WorkDispatcher`] seam without forking the
//! binary. The `sie-gateway` binary uses the same library: `main.rs` only
//! calls [`run()`], which holds the command line and the start-up code.
//!
//! A composition imports from [`composition`], the supported surface. Every
//! other path is internal.

pub mod canonical_json;
pub mod composition;
pub mod config;
pub mod discovery;
pub mod endpoint;
pub mod error;
pub mod handlers;
pub mod health_mode;
pub mod http_error;
pub mod middleware;
pub mod nats;
pub mod observability;
pub mod openapi;
pub mod queue;
pub mod routing;
mod run;
pub mod server;
pub mod state;
pub mod types;

pub use run::run;
