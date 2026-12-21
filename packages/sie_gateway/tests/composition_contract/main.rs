//! A compile-time contract for compositions that embed the gateway crate.
//!
//! A composition imports the crate's items by path, implements its
//! extension traits and builds some of its structs field by field. This test
//! does the same from outside the crate, one submodule per area of the crate:
//!
//! - every item a composition names is named here by its path, so moving or
//!   renaming one fails to compile;
//! - each extension trait is implemented with every method, so a new
//!   required method or a changed signature fails to compile;
//! - each struct a composition builds field by field is taken apart and
//!   rebuilt with every field and no `..`, so a new field fails to compile.
//!
//! `constructors` builds the types that have a constructor or a `Default` the
//! way a composition should, so that a new field does not break it.
//!
//! `composition` names the same items through `sie_gateway::composition`, the
//! supported surface. The other submodules name them by the internal paths
//! that define them.
//!
//! A change that fails here breaks such a composition too. Either keep the
//! old shape or change this test in the same pull request, where the break
//! is visible to the reviewer.

mod composition;
mod config;
mod constructors;
mod handlers;
mod http_error;
mod middleware;
mod observability;
mod queue;
mod server;
mod state;
mod types;
mod work_item;
