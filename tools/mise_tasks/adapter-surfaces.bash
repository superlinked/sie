#!/usr/bin/env bash
#MISE description="Regenerate the adapter surfaces manifest beside the bundles"
set -euo pipefail

[[ -n "${SIE_LOCK_VERIFIED:-}" ]] || mise exec -- uv lock --check --project .
mise exec -- uv run --frozen --project . --package sie-server \
    python -m sie_server.adapters.surfaces --output packages/sie_server/bundles/adapter_surfaces.json
