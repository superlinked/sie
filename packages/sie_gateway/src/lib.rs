//! Library target for the SIE gateway.
//!
//! A downstream composition crate reuses the HTTP router, the registries and
//! the [`composition::queue::WorkDispatcher`] seam through this library
//! without forking the binary. The `sie-gateway` binary uses the same library:
//! `main.rs` only calls [`run()`], which holds the command line and the
//! start-up code.
//!
//! [`composition`] and [`run()`] are the whole interface. Every other module
//! is private, so an import of an internal path does not compile:
//!
//! ```compile_fail,E0603
//! use sie_gateway::server::AppState;
//! ```
//!
//! ```
//! use sie_gateway::composition::server::AppState;
//! ```

mod canonical_json;
pub mod composition;
mod config;
mod discovery;
mod endpoint;
mod handlers;
mod health_mode;
mod http_error;
mod middleware;
mod nats;
mod observability;
mod openapi;
mod queue;
mod routing;
mod run;
mod server;
mod state;
mod types;

pub use run::run;
