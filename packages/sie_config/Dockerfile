# syntax=docker/dockerfile:1.6
# SIE Config Service - Config control plane for SIE clusters
# Lightweight image (~150MB) - no GPU dependencies
#
# Build:
#   docker build -t sie-config:latest -f packages/sie_config/Dockerfile .
#
# Run:
#   docker run -p 8080:8080 sie-config:latest

ARG UV_VERSION=0.9.28

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# =============================================================================
# Lock export: pin every third-party dependency to the workspace uv.lock
# =============================================================================
FROM python:3.12-slim AS lock

COPY --from=uv /uv /bin/uv
WORKDIR /lock
COPY pyproject.toml uv.lock ./
COPY packages/sie_sdk/pyproject.toml packages/sie_sdk/pyproject.toml
COPY packages/sie_config/pyproject.toml packages/sie_config/pyproject.toml
RUN uv export --frozen --package sie-config --no-dev --no-emit-workspace --no-hashes \
        --output-file /constraints.txt

# =============================================================================
# Dependency builder: install service dependencies
# =============================================================================
FROM python:3.12-slim AS builder

WORKDIR /app

COPY --from=lock /constraints.txt /tmp/constraints.txt

# Copy sie-sdk first (dependency of sie-config)
COPY packages/sie_sdk /tmp/sie_sdk

# Copy sie-config files
COPY packages/sie_config/pyproject.toml ./
COPY packages/sie_config/src src/

# Create venv and install everything with pip
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m venv .venv \
    && .venv/bin/pip install --upgrade pip \
    && .venv/bin/pip install \
        --constraint /tmp/constraints.txt \
        -e /tmp/sie_sdk \
        -e "."

# Clean up to reduce image size
RUN find .venv -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true \
    && find .venv -type f -name "*.pyc" -delete 2>/dev/null || true \
    && find .venv -type d -name "tests" -exec rm -rf {} + 2>/dev/null || true \
    && find .venv -type d -name "test" -exec rm -rf {} + 2>/dev/null || true

# =============================================================================
# Runtime image: minimal config service
# =============================================================================
FROM python:3.12-slim AS runtime

# Create non-root user
RUN groupadd --gid 1000 sie \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash sie

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder --chown=sie:sie /app/.venv /app/.venv

# Copy source code (pip -e creates editable install with .pth pointing to src)
COPY --from=builder --chown=sie:sie /app/src /app/src

# Copy sie-sdk source (installed as editable in /tmp)
COPY --from=builder --chown=sie:sie /tmp/sie_sdk/src /tmp/sie_sdk/src

# Copy model and bundle configs (required for ModelRegistry)
# Config service needs these to know which models exist and their bundle mappings
COPY --chown=sie:sie packages/sie_server/bundles /app/bundles
COPY --chown=sie:sie packages/sie_server/models /app/models

# Set up PATH and model config paths
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SIE_BUNDLES_DIR=/app/bundles \
    SIE_MODELS_DIR=/app/models

USER sie

# Default port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz')" || exit 1

# Default command
ENTRYPOINT ["sie-config", "serve"]
CMD ["--port", "8080"]
