#!/usr/bin/env bash
# Check both Rust dependency graphs against the current RustSec advisory database.

set -euo pipefail

mise run gateway-deny -- advisories
mise exec -- cargo-deny --locked --manifest-path packages/sie_server_rust/Cargo.toml --all-features \
    --config deny.toml check advisories
