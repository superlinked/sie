from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Iterable
from datetime import UTC, datetime
from ipaddress import ip_address
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Request, Response
from yaml.constructor import ConstructorError

from sie_config import json_codec
from sie_config import metrics as sie_metrics
from sie_config.config_store import ConfigStore, StoreUnavailableError, as_replacement, is_replacement
from sie_config.model_registry import (
    BundleConflictError,
    ModelNotFoundError,
    ModelRegistry,
    ProfileConflictError,
    completed_append,
    parse_model_spec,
    redirects_generation_lora,
    selectable_loras,
    undeclared_upstreams,
    validate_routing_config,
)
from sie_config.model_schema import can_stand_alone, missing_for_a_worker, model_config_schema_errors
from sie_config.nats_publisher import NatsPublisher, PartialPublishError
from sie_config.types import AuditEntry

logger = logging.getLogger(__name__)
audit_logger = logging.getLogger("sie.audit")

router = APIRouter(prefix="/v1/configs", tags=["config"])

_MAX_CONFIG_BODY_BYTES = 1_048_576  # 1 MiB
# ':' and '@' are admitted because a custom-model NAME may carry a ':variant'
# and/or '@N' version suffix (control_plane `_MODEL_NAME_RE`, dispatcher
# `_MODEL_ID_RE`), and the served id `<slug>/<name>` reaches this write-path
# validator on both add (append) and DELETE (DPA erase tombstone). Rejecting
# them here 400s the tombstone, which wedges an erase forever (§6.9). They are
# path-safe: `..`, '\\', and the '/status' route-ambiguity guard in
# `_validate_model_id` still fire regardless of the class, and ConfigStore maps
# '/' -> '__' on disk while ':'/'@' are ordinary POSIX filename chars that
# introduce no separator and cannot escape the models dir.
_MODEL_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._/:@-]*$")
# The store names a file after the id with '/' as '__'. A file name holds at most
# 255 bytes, and a temporary one adds 19 of its own: a prefix and two suffixes.
_MAX_MODEL_FILE_STEM = 236
# An alias is matched lower-cased by the gateway, which also reads a trailing
# ':profile' and a '__' path spelling on the requested name, so neither may
# appear in the alias itself.
_ALIAS_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._/-]*$")
# Separates the LoRA from the model spec in an alias target. '?' cannot occur in
# a model id, so a gateway that predates it finds no such model and answers 404
# instead of serving the model without the LoRA.
_ALIAS_LORA_SEPARATOR = "?lora="
_ALIAS_LORA_PATTERN = re.compile(r"^[a-zA-Z0-9_][a-zA-Z0-9._/-]*$")
_MAX_ALIAS_LENGTH = 256
_MAX_ALIAS_BODY_BYTES = 65_536
# A resolve body is {"model", "bundle"}: two short strings.
_MAX_RESOLVE_BODY_BYTES = 16_384
# The size of a model config once every YAML alias is written out: one per
# mapping, list, scalar and key, plus the length of each string and key and at
# most the characters JSON writes for any other scalar. The largest model config
# in the repository, google/gemma-4-31B-it, is 11,619. This cap is about 360
# times that. The densest 1 MiB body without aliases measured, a list of nulls,
# is about 3.1 million, so a body within the 1 MiB cap passes this one only
# through aliases. It also bounds the keys that YAML ``<<`` merges copy.
_MAX_EXPANDED_CONFIG_SIZE = 4_194_304
# The deepest a model config may nest, its root mapping at level 1. The gateway
# reads each exported config's ``raw_yaml``, and each NATS model delta, with
# serde_saphyr, whose default budget refuses past 64 levels. It reads the whole
# export with serde_json, whose default limit refuses 128 levels: the export
# wraps each ``model_config`` in 3 more, so a config there may reach 124. The
# bundle config hash writer refuses past 255 levels. The deepest model config
# in the repository, superlinked/pii-redact, nests 8 levels.
_MAX_CONFIG_DEPTH = 64
# The most YAML nodes (mappings, lists and scalars, keys included) a model
# config may hold once its aliases are written out. The gateway reads each
# stored config with serde_saphyr, whose default budget refuses past 250,000
# nodes or 1,000,000 events. The cap is 1,000 under that, so a key the server
# adds that the check missed cannot take a stored config past it. sie-config
# writes configs without anchors or aliases (``_StoredConfigDumper``), so each
# node is written once, and with at most two events per node and four per
# document the event budget holds too. The largest model config in the
# repository, google/gemma-4-31B-it, holds 986 nodes.
_MAX_CONFIG_NODES = 249_000
# The longest mapping key written as a simple ``key: value``. PyYAML writes
# a key of fewer than 128 characters that way, in double quotes when it holds
# a character it does not print, each such character escaped as up to ten.
# serde_saphyr reads a simple key of at most 1,024 characters, so a longer
# key is written in the explicit ``? key`` form.
_MAX_SIMPLE_KEY_CHARS = 100
# The most digits an integer from -(2**63) to 2**64 - 1 has in any base YAML
# reads, after its sign, ``0b`` or ``0x`` and leading zeros: 64 binary digits.
# It also bounds the parts of a base-60 integer and the digits of each part.
_MAX_INT_DIGITS = 64
_MAX_ALIASES = 1024

# In-memory idempotency cache: maps Idempotency-Key -> (status_code, response_body, payload_hash).
# The cache, its guarding lock, and the in-flight event map are all held
# on `app.state` (see `_get_idempotency_state`). They MUST NOT live at
# module scope for the same reason `_WRITE_LOCK` doesn't: `asyncio.Lock`
# and `asyncio.Event` bind to the first event loop that awaits them, so a
# module-level instance would raise
# `RuntimeError: ... is bound to a different event loop` the moment any
# second loop (test harness, subinterpreter, etc.) touches it.
_MAX_IDEMPOTENCY_CACHE_SIZE = 1000
_APP_STATE_IDEMPOTENCY_ATTR = "_config_idempotency_state"
_APP_STATE_IDEMPOTENCY_LOOP_ATTR = "_config_idempotency_state_loop"


class _IdempotencyState:
    """Per-app container for idempotency state.

    Lifetime:
    -   `cache` survives across event loops. It's a plain dict holding
        completed response bytes — no loop-bound primitives in it — so
        carrying it forward is what lets `TestClient` (which spins up a
        fresh `asyncio` loop per request) still observe prior results.
    -   `lock` and every `_IdempotencyInFlight.event` are loop-bound
        and must be rebuilt any time the running loop changes. We do
        this lazily in `_get_idempotency_state`: when the running loop
        doesn't match `_loop`, we swap `lock` for a fresh one and drop
        `in_flight` (any waiters on the old loop are gone anyway). The
        cache is left intact.
    """

    __slots__ = ("_loop", "cache", "in_flight", "lock")

    def __init__(self) -> None:
        self.cache: OrderedDict[str, tuple[int, str, str]] = OrderedDict()
        self.lock = asyncio.Lock()
        self.in_flight: dict[str, _IdempotencyInFlight] = {}
        self._loop = asyncio.get_running_loop()

    def rebind_to_current_loop(self) -> None:
        """Rebuild loop-bound primitives against the current event loop.

        Called from `_get_idempotency_state` when the running loop has
        changed since the last time we touched the state. `cache` is
        intentionally preserved — its contents are loop-agnostic response
        bytes. `in_flight` is dropped because every Event in it is
        pinned to a dead loop; anything waiting on them has gone with
        the loop.
        """
        self.lock = asyncio.Lock()
        self.in_flight = {}
        self._loop = asyncio.get_running_loop()

    def clear(self) -> None:
        self.cache.clear()
        self.in_flight.clear()


class _IdempotencyInFlight:
    """Loop-bound state for one in-flight idempotent write."""

    __slots__ = ("event", "exception", "payload_hash", "succeeded")

    def __init__(self, payload_hash: str) -> None:
        self.event = asyncio.Event()
        self.exception: BaseException | None = None
        self.payload_hash = payload_hash
        self.succeeded = False


# Per-app write lock is stored on `app.state._config_write_lock` and
# lazily created on first use. We cannot use a module-level
# `asyncio.Lock()` here because `asyncio.Lock` binds to the running
# event loop the first time it's awaited; a module-level instance
# would therefore break any test that runs multiple
# `asyncio.run(...)` iterations against the same app, and would also
# fall apart if the process ever hosts more than one event loop
# (subinterpreters, threaded test harnesses, etc.). Storing the lock
# on `app.state` scopes its lifetime to the app and its event loop.
#
# Why serialize this critical section at all:
#   - `ConfigStore.increment_epoch` is a naive read-modify-write on
#     the epoch file. Concurrent writers would both read N, both
#     write N+1, and we'd lose an epoch bump (and the NATS monotonic
#     sequence number the gateway poller relies on).
#   - The epoch is raised before anything is written. A change without a
#     new epoch would look unchanged to a retry, and no gateway would hear
#     of it. A new epoch without a change costs each reader one export.
#   - Disk persist must happen before the in-memory registry mutation
#     so a restart cannot observe a registry-only model that has no
#     backing YAML. That invariant only holds if nothing slips
#     between persist and mutate.
#   - NATS publish is part of the same "one write = one delta"
#     contract, so concurrent writes must serialize their publishes
#     to keep the epoch ordering on the wire monotonic per bundle.
#   - `GET /v1/configs/export` also takes this lock so its
#     `(epoch, models)` pair is a real serialization point; without
#     that, a gateway bootstrapping mid-write could receive an epoch
#     that is ahead of the models list and silently wedge on the
#     poller's `remote == local` "in sync" branch.
#
# All read endpoints (`/models`, `/bundles`, `/epoch`, ...) remain
# fully concurrent.
_APP_STATE_WRITE_LOCK_ATTR = "_config_write_lock"
_APP_STATE_WRITE_LOOP_ATTR = "_config_write_lock_loop"


def _get_write_lock(app_state: Any) -> asyncio.Lock:
    """Lazily fetch-or-create the per-app write lock, event-loop-bound.

    `asyncio.Lock()` in Python 3.10+ binds to whichever event loop is
    running when the lock is first awaited. That's fine in production
    (uvicorn owns a single long-lived loop), but it means an app
    instance that is reused across multiple `asyncio.run(...)` calls
    (e.g. a test module that spins up fresh loops per test) would
    inherit a lock bound to a dead loop and raise
    `RuntimeError: ... is bound to a different event loop`.

    Fix: store the lock on `app.state` keyed by the current running
    loop. If the running loop doesn't match the loop the lock was
    created on, rebuild — safe because per-loop execution is
    non-overlapping by construction.
    """
    running_loop = asyncio.get_running_loop()
    existing_lock = getattr(app_state, _APP_STATE_WRITE_LOCK_ATTR, None)
    existing_loop = getattr(app_state, _APP_STATE_WRITE_LOOP_ATTR, None)
    if existing_lock is None or existing_loop is not running_loop:
        new_lock = asyncio.Lock()
        setattr(app_state, _APP_STATE_WRITE_LOCK_ATTR, new_lock)
        setattr(app_state, _APP_STATE_WRITE_LOOP_ATTR, running_loop)
        return new_lock
    return existing_lock


# Exports queue here, one at a time, before they take the write lock. The write
# lock is FIFO, so without this a burst of N exports would put a write behind N
# snapshot builds; with it, a write waits behind at most one.
_APP_STATE_EXPORT_GATE_ATTR = "_config_export_gate"
_APP_STATE_EXPORT_LOOP_ATTR = "_config_export_gate_loop"


def _get_export_gate(app_state: Any) -> asyncio.Lock:
    """Per-app export single-flight lock, event-loop-bound like the write lock."""
    running_loop = asyncio.get_running_loop()
    existing_gate = getattr(app_state, _APP_STATE_EXPORT_GATE_ATTR, None)
    if existing_gate is None or getattr(app_state, _APP_STATE_EXPORT_LOOP_ATTR, None) is not running_loop:
        existing_gate = asyncio.Lock()
        setattr(app_state, _APP_STATE_EXPORT_GATE_ATTR, existing_gate)
        setattr(app_state, _APP_STATE_EXPORT_LOOP_ATTR, running_loop)
    return existing_gate


def _get_idempotency_state(app_state: Any) -> _IdempotencyState:
    """Lazily fetch-or-create the per-app idempotency state.

    Same event-loop-binding reasoning as `_get_write_lock`, but with an
    important wrinkle: the LRU `cache` MUST survive loop changes, else
    `TestClient` (which creates a fresh `asyncio` loop per request) and
    any other multi-loop host would never see the replay it just cached.
    We therefore preserve the `_IdempotencyState` object itself and only
    rebind its `asyncio.Lock` + clear `in_flight` when the running loop
    changes. Any waiters on `in_flight` events from a dead loop went
    away with it, so dropping them here is safe.
    """
    running_loop = asyncio.get_running_loop()
    existing: _IdempotencyState | None = getattr(app_state, _APP_STATE_IDEMPOTENCY_ATTR, None)
    existing_loop = getattr(app_state, _APP_STATE_IDEMPOTENCY_LOOP_ATTR, None)
    if existing is None:
        new_state = _IdempotencyState()
        setattr(app_state, _APP_STATE_IDEMPOTENCY_ATTR, new_state)
        setattr(app_state, _APP_STATE_IDEMPOTENCY_LOOP_ATTR, running_loop)
        return new_state
    if existing_loop is not running_loop:
        existing.rebind_to_current_loop()
        setattr(app_state, _APP_STATE_IDEMPOTENCY_LOOP_ATTR, running_loop)
    return existing


async def _idempotency_claim(
    idem: _IdempotencyState,
    idempotency_key: str,
    body_hash: str,
) -> tuple[Response | None, _IdempotencyInFlight | None]:
    """Wait-or-claim an idempotent write, mirroring ``add_model`` exactly.

    Returns ``(response, owner)``: exactly one is non-``None``. A non-``None``
    ``response`` is a cached/synthetic replay the caller must return verbatim;
    a non-``None`` ``owner`` is the in-flight marker this caller now owns and
    must later resolve via :func:`_idempotency_finalize` / :func:`_idempotency_fail`.
    Factored out of ``add_model`` so ``PUT`` shares byte-identical semantics
    (mismatch=422, cancelled/aborted owner=503, evicted-replay=200).
    """
    waited_in_flight: _IdempotencyInFlight | None = None
    while True:
        if waited_in_flight is not None:
            if waited_in_flight.exception is not None:
                if isinstance(waited_in_flight.exception, asyncio.CancelledError):
                    raise HTTPException(
                        status_code=503,
                        detail={
                            "error": "idempotent_inflight_cancelled",
                            "idempotency_key": idempotency_key,
                            "message": (
                                "The prior in-flight request with this Idempotency-Key was cancelled "
                                "before it completed. Retry the request to execute it."
                            ),
                        },
                    ) from waited_in_flight.exception
                raise waited_in_flight.exception
            if not waited_in_flight.succeeded:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": "idempotent_inflight_aborted",
                        "idempotency_key": idempotency_key,
                        "message": (
                            "The prior in-flight request with this Idempotency-Key ended without "
                            "a completed response. Retry the request to execute it."
                        ),
                    },
                )

        async with idem.lock:
            cached = idem.cache.get(idempotency_key)
            if cached is not None:
                cached_status, cached_body, cached_payload_hash = cached
                if body_hash != cached_payload_hash:
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "error": "idempotency_mismatch",
                            "message": "Idempotency-Key reused with different payload.",
                        },
                    )
                return (
                    Response(content=cached_body, status_code=cached_status, media_type="application/json"),
                    None,
                )
            if waited_in_flight is not None:
                return (
                    Response(
                        content=json_codec.dumps(
                            {
                                "error": "idempotent_replay_evicted",
                                "idempotency_key": idempotency_key,
                                "message": (
                                    "A prior request with this Idempotency-Key completed successfully, "
                                    "but its cached response was evicted. The write was applied exactly once; "
                                    "query GET /v1/configs/models/{id} to see the current state."
                                ),
                            }
                        ).decode(),
                        status_code=200,
                        media_type="application/json",
                    ),
                    None,
                )
            in_flight = idem.in_flight.get(idempotency_key)
            if in_flight is None:
                owner = _IdempotencyInFlight(body_hash)
                idem.in_flight[idempotency_key] = owner
                return (None, owner)
            if body_hash != in_flight.payload_hash:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error": "idempotency_mismatch",
                        "message": "Idempotency-Key reused with different payload.",
                    },
                )
        waited_in_flight = in_flight
        await in_flight.event.wait()


def _emit_audit_log(
    request: Request,
    *,
    event: str,
    status: int,
    model: str | None = None,
    latency_ms: float | None = None,
    body_bytes: int | None = None,
) -> None:
    """Emit a structured audit log entry for config API operations."""
    token = _extract_bearer_token(request.headers.get("Authorization", ""))
    token_id = hashlib.sha256(token.encode()).hexdigest()[:12] if token else None

    entry = AuditEntry(
        event=event,
        method=request.method,
        endpoint=str(request.url.path),
        status=status,
        token_id=token_id,
        model=model,
        body_bytes=body_bytes,
        latency_ms=latency_ms,
    )
    audit_logger.info(json_codec.dumps(entry.to_dict()).decode())


def _validate_route_id(model_id: str) -> None:
    """Validate the id of a model or a profile route, against path traversal and gateway route ambiguity."""
    if ".." in model_id or "\\" in model_id or not _MODEL_ID_PATTERN.fullmatch(model_id):
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_model_id", "message": "Model ID contains invalid characters."},
        )
    # The gateway's `GET /v1/configs/models/{*id}` uses a `/status` suffix
    # as an in-band signal for the worker-ack status endpoint. A model id
    # ending in `/status` would collide with that dispatcher and make the
    # config-read URL ambiguous. Reject at ingest rather than paper over
    # it on the gateway side.
    if model_id == "status" or model_id.endswith("/status"):
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_model_id",
                "message": "Model ID must not end with '/status' (reserved for the gateway status endpoint).",
            },
        )


def _validate_model_id(model_id: str) -> None:
    """Validate the id of a model, which the store must be able to hold as a file name."""
    _validate_route_id(model_id)
    if "__" in model_id or len(model_id.replace("/", "__")) > _MAX_MODEL_FILE_STEM:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_model_id",
                "message": (
                    f"Model ID must not contain '__' and may hold at most {_MAX_MODEL_FILE_STEM} characters, "
                    "each '/' counted twice."
                ),
            },
        )


def _incomplete_warning(config: dict[str, Any] | None) -> list[str]:
    """The warning for a stored model that no worker can load."""
    missing = missing_for_a_worker(config) if config else []
    if not missing:
        return []
    return [
        f"model_incomplete: No worker can load this model: {'; '.join(missing)}. "
        "From 0.17.0, sie-config refuses a new or changed model like this."
    ]


def _update_models_gauge(model_registry: ModelRegistry, config_store: ConfigStore | None) -> None:
    """Report how many models there are. The change they come from is stored, so a failure here must not end it."""
    try:
        api_count = len(config_store.list_models()) if config_store else 0
    except StoreUnavailableError:
        logger.warning("Cannot count the stored models", exc_info=True)
        return
    total = len(model_registry.list_models())
    sie_metrics.update_models_gauge(api_count=api_count, filesystem_count=max(total - api_count, 0))


async def _read_capped_body(request: Request, limit: int, message: str) -> bytes:
    """Read the request body, answering 413 as soon as it is known to exceed ``limit`` bytes.

    A declared ``Content-Length`` over the limit is refused before any read. A
    chunked body, or one longer than it declared, is refused once the bytes
    received pass the limit, so the service never buffers more than that.
    """
    too_large = HTTPException(status_code=413, detail={"error": "payload_too_large", "message": message})
    declared = request.headers.get("content-length", "")
    if declared.isascii() and declared.isdigit():
        # Leading zeros are dropped and the length compared before int(), which
        # refuses strings of more than 4300 digits.
        digits = declared.lstrip("0") or "0"
        if len(digits) > len(str(limit)) or int(digits) > limit:
            raise too_large
    received = bytearray()
    async for chunk in request.stream():
        received += chunk
        if len(received) > limit:
            raise too_large
    return bytes(received)


_PAST_EXPANSION_CAP = f"is larger than {_MAX_EXPANDED_CONFIG_SIZE} once its aliases are written out"
_PAST_NODE_CAP = f"holds more than {_MAX_CONFIG_NODES} YAML nodes once its aliases are written out"


class _StoredConfigDumper(yaml.SafeDumper):
    """The Dumper for the model YAML sie-config stores, exports and publishes.

    It writes a value shared through YAML aliases in full at each use, where
    PyYAML writes an anchor and aliases: the gateway's serde_saphyr refuses
    100 or more aliases of one anchor, and more than 50,000 in all. It writes
    a key longer than ``_MAX_SIMPLE_KEY_CHARS`` in the explicit ``? key`` form.
    A value safe_dump cannot write raises rather than becoming a ``!!python``
    tag no reader of the stored YAML accepts.
    """

    def ignore_aliases(self, data: Any) -> bool:  # noqa: ARG002 -- every value, whatever it is
        return True

    def check_simple_key(self) -> bool:
        if isinstance(self.event, yaml.ScalarEvent) and len(self.event.value) > _MAX_SIMPLE_KEY_CHARS:
            return False
        return super().check_simple_key()


def _dump_stored_config(config: dict[str, Any]) -> str:
    """The YAML sie-config stores for a model config, as the gateway reads it."""
    return yaml.dump(config, Dumper=_StoredConfigDumper, default_flow_style=False, sort_keys=False)


def _stored_yaml(config: dict[str, Any]) -> str:
    """The YAML a write stores and publishes for ``config``, refusing with 422 a config past the caps."""
    _reject_past_stored_caps(config)
    return _dump_stored_config(config)


def _replacement_yaml(config: dict[str, Any]) -> str:
    """The YAML a PUT stores, marked as a replacement if ``config`` can stand alone.

    Any other body, such as an append that was read back and changed, would stay
    unusable at every restart, so the built-in model may complete it.
    """
    config_yaml = _stored_yaml(config)
    return as_replacement(config_yaml) if can_stand_alone(config) else config_yaml


def _reject_past_stored_caps(config: dict[str, Any]) -> None:
    """Reject with 422 a model config past ``_MAX_EXPANDED_CONFIG_SIZE`` or ``_MAX_CONFIG_NODES``.

    Called on the exact config a write stores or publishes. Intake checks the
    body, but an append merges it into the stored model and a PUT adds
    ``sie_id``, so the written config can pass a cap the body fit.
    """
    for check, cap, problem in (
        (json_codec.first_expansion_past, _MAX_EXPANDED_CONFIG_SIZE, _PAST_EXPANSION_CAP),
        (json_codec.first_node_count_past, _MAX_CONFIG_NODES, _PAST_NODE_CAP),
    ):
        path = check(config, cap)
        if path is not None:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "validation_error",
                    "details": [{"field": path, "message": f"'{path}' {problem}"}],
                },
            )


def _reject_values_json_cannot_carry(config: dict[str, Any]) -> None:
    """Reject with 422 a config holding a value or key JSON cannot carry, naming where.

    That is a mapping or list that holds itself through a YAML alias, one
    nested deeper than ``_MAX_CONFIG_DEPTH``, a config that passes
    ``_MAX_EXPANDED_CONFIG_SIZE`` or ``_MAX_CONFIG_NODES`` once its aliases are written out,
    a YAML ``.nan`` or ``.inf``, a key that is not a string, and any other value
    outside mappings, lists, strings, integers, finite floats, booleans, null,
    dates and datetimes, such as ``!!binary``, ``!!set`` or a string with an
    unpaired surrogate.
    """
    # Each check runs only once the ones before it pass: past the expansion cap,
    # a later check would walk an aliased value once per use.
    for check, problem in (
        (json_codec.first_cycle, "holds a mapping or list that contains it"),
        (
            lambda value: json_codec.first_deeper_than(value, _MAX_CONFIG_DEPTH),
            f"nests deeper than {_MAX_CONFIG_DEPTH} levels",
        ),
        (
            lambda value: json_codec.first_expansion_past(value, _MAX_EXPANDED_CONFIG_SIZE),
            _PAST_EXPANSION_CAP,
        ),
        (lambda value: json_codec.first_node_count_past(value, _MAX_CONFIG_NODES), _PAST_NODE_CAP),
        (json_codec.first_non_finite, "is not a finite number"),
        (json_codec.first_non_str_key, "is a mapping key that is not a string"),
        (json_codec.first_unsupported_value, "is not a value JSON can carry"),
    ):
        path = check(config)
        if path is not None:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "validation_error",
                    "details": [{"field": path, "message": f"'{path}' {problem}"}],
                },
            )


def _yaml_refusal(node: yaml.Node, message: str) -> HTTPException:
    mark = node.start_mark
    return HTTPException(
        status_code=422,
        detail={
            "error": "validation_error",
            "details": [{"message": f"{message} (line {mark.line + 1}, column {mark.column + 1})"}],
        },
    )


def _significant_digits(digits: str) -> int:
    """The length of ``digits`` after its leading zeros, counting any Unicode decimal zero as one."""
    for index, char in enumerate(digits):
        if unicodedata.decimal(char, None) != 0:
            return len(digits) - index
    return 0


class _RequestLoader(yaml.SafeLoader):
    """SafeLoader for request bodies that refuses, with 422, YAML that grows while it loads.

    PyYAML builds a ``<<`` merge by copying every key of each merged mapping
    into the mapping that merges it, so a mapping that merges ten aliases of
    the one before holds ten copies of its keys, and a chain of them grows
    tenfold per level inside ``safe_load``. PyYAML flattens each merge source
    before the mapping that merges it copies its keys, so counting the keys of
    every flattened mapping as its flatten returns counts each copy before it
    is made. A document whose mappings hold more than
    ``_MAX_EXPANDED_CONFIG_SIZE`` keys while it loads is refused. Merges run in
    PyYAML's own order, so a document within the cap loads as ``safe_load``
    loads it. An integer of more than ``_MAX_INT_DIGITS`` digits, after its
    sign, radix prefix and leading zeros, cannot be in range and is refused
    before it is converted: a base-60 integer converts in time quadratic in its
    length, and a decimal one past 4,300 digits raises ValueError. A scalar
    its tag cannot read, such as ``!!int ""`` or ``!!bool maybe``, is a
    ConstructorError at its position, which the endpoints answer with 400.
    """

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self._held_keys = 0

    def compose_mapping_node(self, anchor: str | None) -> yaml.MappingNode:
        # PyYAML keeps the last of two equal keys and drops the first without a word.
        node = super().compose_mapping_node(anchor)
        given = set()
        for key, _value in node.value:
            if isinstance(key, yaml.ScalarNode) and key.tag != "tag:yaml.org,2002:merge":
                if (key.tag, key.value) in given:
                    raise _yaml_refusal(key, f"'{key.value[:64]}' is given twice")
                given.add((key.tag, key.value))
        return node

    def construct_object(self, node: yaml.Node, deep: bool = False) -> Any:
        # PyYAML's int, float, bool and timestamp constructors raise these on
        # text their tag cannot read, where a YAML error is meant.
        try:
            return super().construct_object(node, deep=deep)
        except (ValueError, LookupError, AttributeError, TypeError) as e:
            if isinstance(node, yaml.ScalarNode):
                text = repr(node.value[:64])
            else:
                text = "this sequence" if isinstance(node, yaml.SequenceNode) else "this mapping"
            raise ConstructorError(None, None, f"{text} cannot be read as {node.tag}", node.start_mark) from e

    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        super().flatten_mapping(node)
        self._held_keys += len(node.value)
        if self._held_keys > _MAX_EXPANDED_CONFIG_SIZE:
            raise _yaml_refusal(
                node, f"'<<' merges make mappings hold more than {_MAX_EXPANDED_CONFIG_SIZE} keys while loading"
            )

    def construct_yaml_int(self, node: yaml.ScalarNode) -> int:
        # construct_scalar refuses a sequence or mapping tagged !!int. YAML reads
        # leading zeros as octal, hex or binary, which convert in linear time,
        # and int() skips whitespace before them. A base-60 integer converts
        # each part alone, so each part's digits are counted after its own
        # sign and leading zeros, and the parts are bounded too. int() reads
        # any Unicode decimal digit, so a leading zero is any digit worth 0.
        digits = "".join(str(self.construct_scalar(node)).replace("_", "").split()).lstrip("+-")
        if digits[:2] in ("0b", "0x"):
            digits = digits[2:]
        parts = digits.split(":")
        if len(parts) > _MAX_INT_DIGITS:
            raise _yaml_refusal(node, f"An integer of more than {_MAX_INT_DIGITS} base-60 parts is out of range")
        if any(_significant_digits(part.lstrip("+-")) > _MAX_INT_DIGITS for part in parts):
            raise _yaml_refusal(node, f"An integer of more than {_MAX_INT_DIGITS} digits is out of range")
        return super().construct_yaml_int(node)


_RequestLoader.add_constructor("tag:yaml.org,2002:int", _RequestLoader.construct_yaml_int)


def _load_request_yaml(text: str) -> Any:
    """Load a request body with ``_RequestLoader``, refusing YAML nested too deep to load with 400."""
    loader = _RequestLoader(text)
    try:
        return loader.get_single_data()
    except RecursionError as e:
        raise HTTPException(
            status_code=400,
            detail={"error": "parse_error", "message": "Invalid YAML: nested too deeply to load"},
        ) from e
    finally:
        loader.dispose()


def _reject_worker_schema_errors(config: dict[str, Any]) -> None:
    """Reject a body with 422 when a worker's model-config schema would refuse it."""
    details = model_config_schema_errors(config)
    if details:
        raise HTTPException(
            status_code=422,
            detail={"error": "validation_error", "details": details},
        )


_UPSTREAM_NAMES_ENV = "SIE_UPSTREAM_NAMES"


def _declared_upstream_names() -> frozenset[str] | None:
    """The upstreams the remote workers define, from a comma-separated list. Unset means unknown."""
    raw = os.environ.get(_UPSTREAM_NAMES_ENV)
    if raw is None:
        return None
    return frozenset(name for name in (part.strip() for part in raw.split(",")) if name)


def _reject_undeclared_upstreams(model_id: str, profiles: dict[str, Any], written: dict[str, Any]) -> None:
    """Reject with 422 a written remote profile that names an upstream outside ``SIE_UPSTREAM_NAMES``.

    ``profiles`` is the model's profile set after the write, which ``extends`` resolves
    against. Only the ``written`` profiles are checked.
    """
    declared = _declared_upstream_names()
    if declared is None:
        return
    undeclared = undeclared_upstreams(profiles, written, declared)
    if undeclared:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "validation_error",
                "details": [
                    {"message": f"Profile '{name}' of '{model_id}' names an undefined upstream {upstream!r}"}
                    for name, upstream in undeclared.items()
                ],
            },
        )


def _load_filesystem_yaml(models_dir: Any, model_name: str) -> str | None:
    """Load raw YAML for a filesystem-backed model (blocking; call via to_thread).

    Tries the canonical `{model_name with / -> __}.yaml` filename first,
    then falls back to scanning every `*.yaml` in the directory and
    matching on the `sie_id` / `name` field inside each file.
    """
    model_path = models_dir / f"{model_name.replace('/', '__')}.yaml"
    if model_path.exists():
        return model_path.read_text()

    for p in models_dir.glob("*.yaml"):
        try:
            content = p.read_text()
            data = yaml.safe_load(content)
        except yaml.YAMLError:
            continue
        if data and (data.get("sie_id") == model_name or data.get("name") == model_name):
            return content
    return None


# A config service reachable at a public URL with NO token is world-readable and
# (for writes) world-writable — a catalog-poisoning vector. A production deploy
# MUST configure a token; refuse to serve open when it hasn't. Self-host / dev
# (no prod env signal) keeps the open-localhost posture.
_PROD_ENVS = frozenset({"prod", "production"})
# The deployment-environment signal. `SIE_DEPLOYMENT_ENV` is what the Helm charts
# set (worker/config deployments, from telemetry.deploymentEnv); `SIE_ENV` is the
# managed control-plane convention (mirrors encryption.py's prod gate). Honor both
# so the guard is armed by whichever the deploy vehicle already sets.
_ENV_SIGNAL_VARS = ("SIE_DEPLOYMENT_ENV", "SIE_ENV")


# Read-scoped credentials, never accepted on a write. `SIE_CONFIG_READ_TOKEN`
# is the one gateways and worker sidecars present and is accepted on every read
# route; `SIE_AUTH_TOKEN` is the inference token and is accepted on every read
# route except the export. `SIE_ADMIN_TOKEN` authorizes reads and writes.
_INFERENCE_ENV_VAR = "SIE_AUTH_TOKEN"
_READ_TOKEN_VARS = ("SIE_CONFIG_READ_TOKEN", _INFERENCE_ENV_VAR)


def _refuse_open_in_prod(*, write: bool) -> None:
    """Raise 403 when no auth token is configured in a production environment."""
    if any(os.environ.get(var, "").strip().lower() in _PROD_ENVS for var in _ENV_SIGNAL_VARS):
        required = "SIE_ADMIN_TOKEN" if write else "SIE_CONFIG_READ_TOKEN (or SIE_ADMIN_TOKEN)"
        raise HTTPException(
            status_code=403,
            detail=f"config service requires {required} in production (refusing to serve unauthenticated)",
        )


def _extract_bearer_token(header: str) -> str:
    """Token from an Authorization header.

    Matches the gateway: trim, then a case-insensitive ``Bearer `` prefix
    (RFC 7235), then trim the token. A raw value with no prefix is kept as-is
    so existing clients that send the token alone still work.
    """
    value = header.strip()
    if value.lower().startswith("bearer "):
        return value[7:].strip()
    return value


def _token_matches(presented: str, expected: str) -> bool:
    """Constant-time comparison that also accepts non-ASCII header values."""
    return hmac.compare_digest(presented.encode(), expected.encode())


def warn_if_read_token_is_admin_token() -> None:
    """Log a startup warning when the config read token equals the admin token."""
    read_token = os.environ.get("SIE_CONFIG_READ_TOKEN")
    admin_token = os.environ.get("SIE_ADMIN_TOKEN")
    if read_token is not None and admin_token is not None and _token_matches(read_token, admin_token):
        logger.warning(
            "SIE_CONFIG_READ_TOKEN equals SIE_ADMIN_TOKEN, so every holder of the read token can write configs; "
            "give the read token its own value"
        )


def _is_loopback_host(host: str) -> bool:
    """Whether a bind address is reachable only from this machine."""
    candidate = host.strip().strip("[]")
    if candidate.lower() == "localhost":
        return True
    try:
        return ip_address(candidate).is_loopback
    except ValueError:
        return False


def warn_about_start(host: str) -> None:
    """Log a warning for every start that 0.17.0 refuses. ``SIE_AUTH_MODE`` has no other effect here yet."""
    mode = os.environ.get("SIE_AUTH_MODE", "").strip()
    if mode not in {"", "auto", "none", "static", "token"}:
        logger.warning(
            "SIE_AUTH_MODE=%r is not a mode that sie-config knows. Set it to none, token, static or auto, in lower "
            "case, or remove it. From 0.17.0, sie-config refuses to start like this.",
            mode,
        )
    declared = [os.environ[var] for var in (*_READ_TOKEN_VARS, "SIE_ADMIN_TOKEN") if var in os.environ]
    if any(token.strip() for token in declared):
        return
    if declared:
        logger.warning(
            "A token variable is set but holds no token, so sie-config refuses every config request. "
            "Set SIE_ADMIN_TOKEN to a token. From 0.17.0, sie-config refuses to start like this."
        )
        return
    loopback = _is_loopback_host(host)
    in_prod = any(os.environ.get(var, "").strip().lower() in _PROD_ENVS for var in _ENV_SIGNAL_VARS)
    if not loopback and not in_prod:
        refusal = " From 0.17.0, sie-config refuses to start like this unless SIE_AUTH_MODE=none is set."
        logger.warning(
            "No token is set and sie-config listens on %s, where other machines can reach it and use it without "
            "a token. Set SIE_ADMIN_TOKEN, or start it with --host 127.0.0.1 to serve only this machine.%s",
            host,
            "" if mode == "none" else refusal,
        )
    elif mode in {"static", "token"}:
        logger.warning(
            "SIE_AUTH_MODE=%s does not protect sie-config while no token is set. Set SIE_ADMIN_TOKEN. "
            "From 0.17.0, sie-config refuses to start like this.",
            mode,
        )
    elif not loopback and mode != "none":
        logger.warning(
            "No token is set, so sie-config refuses every config request in production. Set SIE_ADMIN_TOKEN. "
            "From 0.17.0, sie-config refuses to start like this unless SIE_AUTH_MODE=none is set."
        )


def _configured_read_tokens() -> list[str]:
    return [token for var in _READ_TOKEN_VARS if (token := os.environ.get(var)) is not None]


def _check_read_auth(request: Request, *, accept_inference_token: bool = True) -> None:
    """Validate read auth (a read-scoped token or the admin token)."""
    configured = {
        var: token for var in (*_READ_TOKEN_VARS, "SIE_ADMIN_TOKEN") if (token := os.environ.get(var)) is not None
    }
    if not configured:
        _refuse_open_in_prod(write=False)
        return  # No auth configured (dev / self-host localhost posture)

    token = _extract_bearer_token(request.headers.get("Authorization", ""))
    if not token:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    accepted = [expected for var, expected in configured.items() if accept_inference_token or var != _INFERENCE_ENV_VAR]
    matches = [_token_matches(token, expected) for expected in accepted]
    if not any(matches):
        raise HTTPException(status_code=403, detail="Invalid token")


def _check_write_auth(request: Request) -> None:
    """Validate write auth (admin token only)."""
    admin_token = os.environ.get("SIE_ADMIN_TOKEN")
    if admin_token is None:
        # A configured read-scoped token never implies write access, so writes
        # stay closed rather than falling through to the open dev posture.
        if _configured_read_tokens():
            raise HTTPException(
                status_code=403,
                detail="Write operations require SIE_ADMIN_TOKEN (read tokens are not sufficient).",
            )
        _refuse_open_in_prod(write=True)
        return  # No auth configured at all (dev / self-host localhost posture)

    token = _extract_bearer_token(request.headers.get("Authorization", ""))
    if not token:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    if not _token_matches(token, admin_token):
        raise HTTPException(status_code=403, detail="Admin token required for config mutations")


def _require_model_registry(request: Request) -> ModelRegistry:
    """Return the app's ``ModelRegistry`` or raise ``503`` if it's not loaded.

    The app keeps serving when ``ModelRegistry`` initialization fails (see
    ``app_factory._model_registry``) so ``/readyz`` can correctly report
    ``503``. Config routes used to dereference ``app.state.model_registry``
    unconditionally and return ``500 AttributeError`` in that same state,
    which produced inconsistent probe-vs-route behaviour. Using this helper
    keeps every handler on the same "registry absent → 503" contract and
    makes the error structured rather than an unhandled exception.
    """
    registry: ModelRegistry | None = getattr(request.app.state, "model_registry", None)
    if registry is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "registry_unavailable",
                "message": (
                    "ModelRegistry failed to initialize (e.g. bad bundle/model YAML). "
                    "See /readyz and config service logs; fix the on-disk state and restart."
                ),
            },
        )
    return registry


@router.get("/models")
async def list_models(request: Request) -> dict[str, Any]:
    """List routable model/profile identities with their profiles and source."""
    _check_read_auth(request)
    model_registry = _require_model_registry(request)
    config_store: ConfigStore | None = getattr(request.app.state, "config_store", None)

    api_models = set(await asyncio.to_thread(config_store.list_models)) if config_store else set()

    models = []
    for model_name in model_registry.list_serving_models():
        profile_names = sorted(model_registry.get_route_profile_names(model_name))
        catalog_model_name = model_registry.get_catalog_model_name(model_name)
        source = "api" if catalog_model_name in api_models else "filesystem"
        models.append(
            {
                "model_id": model_name,
                "profiles": profile_names,
                "source": source,
            }
        )

    return {"models": models}


@router.get("/models/{model_id:path}")
async def get_model(request: Request, model_id: str) -> Response:
    """Return the YAML config of a model as it is served, built-in parts included.

    The id of one of its profiles (``org/model:fast``) returns the same model.
    """
    _check_read_auth(request)
    _validate_route_id(model_id)
    config_store: ConfigStore | None = getattr(request.app.state, "config_store", None)
    model_registry = _require_model_registry(request)

    if not model_registry.model_exists(model_id):
        raise HTTPException(
            status_code=404,
            detail={
                "error": "model_not_found",
                "model_id": model_id,
                "message": f"Model '{model_id}' does not exist in the catalog.",
            },
        )

    model_id = model_registry.get_catalog_model_name(model_id)
    content = None
    if config_store:
        _validate_model_id(model_id)
        try:
            content = await asyncio.to_thread(config_store.read_model, model_id)
        except StoreUnavailableError:
            # Without the write lock, a delete can remove the file while it is read.
            if await asyncio.to_thread(config_store.has_model, model_id):
                raise
    if content:
        served = None if is_replacement(content) else model_registry.get_full_config(model_id)
        if served is not None:
            # The store keeps an append as it was sent.
            content = _dump_stored_config(served)
        return Response(content=content, media_type="application/x-yaml")

    raw_yaml = await asyncio.to_thread(_load_filesystem_yaml, model_registry.models_dir, model_id)
    if raw_yaml is not None:
        return Response(content=raw_yaml, media_type="application/x-yaml")

    info = model_registry.get_model_info(model_id)
    if info:
        data = {"sie_id": model_id, "source": "filesystem", "bundles": info.bundles}
        return Response(content=yaml.safe_dump(data, default_flow_style=False), media_type="application/x-yaml")

    raise HTTPException(status_code=404, detail={"error": "model_not_found", "model_id": model_id})


@router.post("/models")
async def add_model(request: Request) -> Response:
    """Add a single model config or append profiles to an existing model."""
    _check_write_auth(request)
    start_time = time.monotonic()

    model_registry = _require_model_registry(request)
    nats_publisher: NatsPublisher | None = getattr(request.app.state, "nats_publisher", None)
    config_store: ConfigStore | None = getattr(request.app.state, "config_store", None)

    # Check NATS availability (required for config distribution)
    if nats_publisher and not nats_publisher.connected:
        raise HTTPException(
            status_code=503,
            detail={"error": "nats_unavailable", "message": "NATS not connected -- cannot distribute config changes."},
        )

    # Parse YAML body
    body = await _read_capped_body(
        request, _MAX_CONFIG_BODY_BYTES, f"Config body exceeds {_MAX_CONFIG_BODY_BYTES} bytes limit."
    )

    # Idempotency-Key support (checked after body read for payload hash).
    # The wait/replay/claim dance is shared with PUT via _idempotency_claim:
    # a non-None replay is returned verbatim; otherwise this request owns the
    # in-flight marker and must resolve it below (success caches + wakes, any
    # error records the exception + wakes so waiters aren't stuck forever).
    idempotency_key = request.headers.get("Idempotency-Key")
    body_hash = hashlib.sha256(body).hexdigest()
    idem = _get_idempotency_state(request.app.state) if idempotency_key else None
    owner_in_flight: _IdempotencyInFlight | None = None
    if idempotency_key and idem is not None:
        replay, owner_in_flight = await _idempotency_claim(idem, idempotency_key, body_hash)
        if replay is not None:
            return replay

    cancellation_deferred = False

    async def _await_committed(awaitable: Any) -> Any:
        """Finish post-commit awaits even if the request task is cancelled."""
        nonlocal cancellation_deferred
        task = asyncio.ensure_future(awaitable)
        while True:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                current_task = asyncio.current_task()
                if current_task is None or not current_task.cancelling():
                    raise
                cancellation_deferred = True
                while current_task.cancelling():
                    current_task.uncancel()
                if task.done():
                    return task.result()

    try:
        try:
            config = _load_request_yaml(body.decode())
        except UnicodeDecodeError as e:
            raise HTTPException(
                status_code=400,
                detail={"error": "parse_error", "message": f"Body is not valid UTF-8: {e.reason} at byte {e.start}"},
            ) from e
        except yaml.YAMLError as e:
            raise HTTPException(
                status_code=400,
                detail={"error": "parse_error", "message": f"Invalid YAML: {e}"},
            ) from e

        if not isinstance(config, dict):
            raise HTTPException(
                status_code=400,
                detail={"error": "parse_error", "message": "Expected YAML mapping at top level"},
            )
        _reject_values_json_cannot_carry(config)
        _reject_worker_schema_errors(config)

        # Validate model ID before touching the registry
        model_id = config.get("sie_id", "")
        if model_id:
            _validate_model_id(model_id)

        # -------------------------------------------------------------
        # Serialize the full write critical section. See `_get_write_lock`
        # docstring for the ordering constraints (increment_epoch → persist
        # → mutate registry → publish). Validation runs inside
        # the lock too, so a concurrent write cannot sneak a conflicting
        # profile in between validation and mutation.
        # -------------------------------------------------------------
        write_lock = _get_write_lock(request.app.state)
        async with write_lock:
            aliases = await _current_aliases(model_registry, config_store)
            _reject_alias_shadowing(aliases, model_id)
            # 1. Validate without mutating the registry so a 422 (invalid
            #    YAML shape, unroutable adapter, append-only conflict)
            #    never leaves the registry inconsistent with disk.
            try:
                created_profiles, skipped_profiles, affected_bundles = model_registry.validate_model_config(config)
            except ProfileConflictError as e:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "content_conflict",
                        "model_id": e.model,
                        "conflicting_profiles": e.profiles,
                        "message": str(e),
                    },
                ) from e
            except ValueError as e:
                raise HTTPException(
                    status_code=422,
                    detail={"error": "validation_error", "details": [{"message": str(e)}]},
                ) from e

            existing_config = model_registry.get_full_config(model_id)
            written_profiles = config.get("profiles") or {}
            _reject_undeclared_upstreams(
                model_id,
                {**((existing_config or {}).get("profiles") or {}), **written_profiles},
                written_profiles,
            )
            if existing_config:
                conflicting_fields = []
                for key, new_value in config.items():
                    if key == "profiles":
                        continue
                    if key in existing_config and existing_config[key] != new_value:
                        conflicting_fields.append(key)
                if conflicting_fields:
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "error": "content_conflict",
                            "model_id": model_id,
                            "conflicting_fields": sorted(conflicting_fields),
                            "message": (
                                f"Top-level field(s) {sorted(conflicting_fields)} already "
                                "exist with different values. Config API is append-only; "
                                "mutating existing metadata is not supported via this endpoint."
                            ),
                        },
                    )

            # 2. 409 conflict detection against what's already on disk.
            #    Only runs for pure-replay writes (no new profiles would be
            #    created). The `skipped_profiles` list already filters out
            #    identical-content replays via `validate_model_config`, so
            #    if we get here with `skipped_profiles` and no `created`,
            #    the incoming profile matches the registry byte-for-byte
            #    (canonical-hash-fields-wise). The disk check picks up the
            #    rare case where the registry is ahead of disk after a
            #    previous crashed write, and we still want 409 rather than
            #    silently accepting a divergent body.
            if not created_profiles and skipped_profiles and config_store:
                existing_yaml = await asyncio.to_thread(config_store.read_model, model_id)
                if existing_yaml:
                    try:
                        existing = yaml.safe_load(existing_yaml) or {}
                        existing_profiles = existing.get("profiles") or {}
                        built_in_profiles: dict[str, Any] = {}
                        if not is_replacement(existing_yaml) and not existing_profiles.keys() >= set(skipped_profiles):
                            built_in_yaml = await asyncio.to_thread(
                                _load_filesystem_yaml, model_registry.models_dir, model_id
                            )
                            built_in_profiles = (yaml.safe_load(built_in_yaml or "") or {}).get("profiles") or {}
                        conflicting = []
                        for pname in skipped_profiles:
                            if pname in built_in_profiles and pname not in existing_profiles:
                                continue  # A stored append lacks the built-in profiles, which the registry compared.
                            new_profile = config.get("profiles", {}).get(pname, {})
                            old_profile = existing_profiles.get(pname, {})
                            if new_profile != old_profile:
                                conflicting.append(pname)
                        if conflicting:
                            raise HTTPException(
                                status_code=409,
                                detail={
                                    "error": "content_conflict",
                                    "model_id": model_id,
                                    "conflicting_profiles": conflicting,
                                    "message": f"Profile(s) {conflicting} exist with different content. Config API is append-only.",
                                },
                            )
                    except yaml.YAMLError:
                        pass

            # 3. Persist FIRST, then mutate the in-memory registry.
            #    A disk-write failure must abort the write before the
            #    in-memory state changes. The registry rebuilds from disk
            #    on restart; if we mutated the registry first and then
            #    failed to persist, a subsequent restart would silently
            #    drop the model while workers had already observed it.
            #
            #    Merge invariants (append-only):
            #      - Existing top-level fields that the new body omits
            #        are PRESERVED (minimal profile-append bodies must
            #        not erase `hf_id`, `max_sequence_length`, etc.).
            #      - A new body may introduce top-level fields that the
            #        stored document doesn't have.
            #      - If both sides set the same non-`profiles` top-level
            #        field with different values, we reject with 409 —
            #        mutating existing metadata is NOT append-only, so
            #        it must go through an explicit operation, not get
            #        smuggled into a profile-append request.
            # The registry keeps the model's fields and profiles, filesystem
            # ones included, and adds what the append lacks. The NATS delta and
            # the export write the model it holds, so that model is checked
            # before anything is written, when the append grows it.
            appended = model_registry.appended_full_config(config, created_profiles)
            # A new top-level field changes the model as a new profile does.
            changed = appended is not None
            if appended is not None:
                broken_aliases = _aliases_broken_by_replacement(
                    model_registry, aliases, model_id, existing_config or {}, appended
                )
                if broken_aliases:
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "error": "model_aliased",
                            "model_id": model_id,
                            "aliases": broken_aliases,
                            "message": (
                                "The new routes may take over an alias target, or an alias selects a LoRA name "
                                "that stands for two LoRAs. Move the aliases first."
                            ),
                        },
                    )

            if appended is not None:
                _reject_past_stored_caps(appended)

            epoch = 0
            config_yaml = ""
            if config_store and changed:
                existing_yaml = await asyncio.to_thread(config_store.read_model, model_id)
                if existing_yaml:
                    try:
                        existing_config = yaml.safe_load(existing_yaml) or {}
                    except yaml.YAMLError:
                        existing_config = {}
                    if not isinstance(existing_config, dict):
                        existing_config = {}
                    if (
                        appended is not None
                        and not is_replacement(existing_yaml)
                        and not can_stand_alone(existing_config)
                    ):
                        # The built-in fields win over these at a restart. The body can make
                        # the document stand alone, so it must not keep an outdated value.
                        profiles = existing_config.get("profiles") or {}
                        completed = {**completed_append(existing_config, appended), "profiles": profiles}
                        existing_config = {key: completed[key] for key in existing_config if key in completed}
                    merged_config: dict[str, Any] = dict(existing_config)

                    conflicting_fields: list[str] = []
                    for key, new_value in config.items():
                        if key == "profiles":
                            continue
                        if key in merged_config and merged_config[key] != new_value:
                            conflicting_fields.append(key)
                        else:
                            merged_config[key] = new_value

                    if conflicting_fields:
                        raise HTTPException(
                            status_code=409,
                            detail={
                                "error": "content_conflict",
                                "model_id": model_id,
                                "conflicting_fields": sorted(conflicting_fields),
                                "message": (
                                    f"Top-level field(s) {sorted(conflicting_fields)} already "
                                    "exist with different values. Config API is append-only; "
                                    "mutating existing metadata is not supported via this endpoint."
                                ),
                            },
                        )

                    merged_profiles = dict(existing_config.get("profiles", {}))
                    merged_profiles.update(config.get("profiles", {}))
                    merged_config["profiles"] = merged_profiles
                else:
                    merged_config = dict(config)

                try:
                    validate_routing_config(merged_config)
                except ValueError as e:
                    raise HTTPException(
                        status_code=422,
                        detail={"error": "validation_error", "details": [{"message": str(e)}]},
                    ) from e
                config_yaml = _stored_yaml(merged_config)
                # An unreadable document is lost, and with it the replacement.
                if existing_yaml and existing_config and is_replacement(existing_yaml):
                    config_yaml = as_replacement(config_yaml)

                # A read-modify-write, so it MUST stay inside `write_lock`, and before the
                # model: an epoch that cannot be raised refuses the request unchanged.
                epoch = await _await_committed(asyncio.to_thread(config_store.increment_epoch))
                # Disk write BEFORE registry mutation.
                await _await_committed(asyncio.to_thread(config_store.write_model, model_id, config_yaml))

            # 4. Commit to in-memory registry now that disk is durable.
            #    Validation already ran above; this call is expected to
            #    succeed. If it does raise (e.g. OOM, bug), the on-disk
            #    YAML is still the source of truth and will be picked up
            #    by the next `reload()` or service restart.
            # The registry checks the model again under its own lock, so the
            # cap holds even if something changed the registry since the
            # check above.
            try:
                applied_created, applied_skipped, applied_affected = model_registry.add_model_config(
                    config, check_full_config=_reject_past_stored_caps
                )
            except ValueError as e:  # pragma: no cover -- defense in depth
                raise HTTPException(
                    status_code=422,
                    detail={"error": "validation_error", "details": [{"message": str(e)}]},
                ) from e
            # The triple from the real mutation is authoritative in case
            # the registry rebuilt bundle mappings differently.
            created_profiles = applied_created
            skipped_profiles = applied_skipped
            affected_bundles = applied_affected

            # The store keeps a partial append as it is, so that later changes to
            # the built-in file still apply. The delta carries the registry's full
            # model, which the bundle hash covers: a worker rejects a partial
            # config, and then takes no work for the whole bundle.
            if changed:
                merged = model_registry.get_full_config(model_id)
                if merged is not None:
                    config_yaml = _dump_stored_config(merged)
                else:
                    # Registry did not retain the model (shouldn't happen,
                    # defensive). Fall back to the raw request body so
                    # we don't publish an empty payload.
                    config_yaml = body.decode()

            # Refresh the canonical `sie.config.models` OTel gauge now that the
            # registry has been mutated. Cheap (in-memory dict scan)
            # and inside the write lock so the count we report is the
            # one that corresponds to the epoch of this write.
            if changed:
                await _await_committed(asyncio.to_thread(_update_models_gauge, model_registry, config_store))

            # 5. Compute bundle config hashes and publish NATS. Publish
            #    stays inside the lock so the `(bundle_id, epoch)` pairs
            #    reach the wire in strict monotonic order per bundle —
            #    gateways rely on that for their `ConfigEpoch` invariant.
            bundle_config_hashes = {}
            for bundle_id in affected_bundles:
                bundle_config_hashes[bundle_id] = model_registry.compute_bundle_config_hash(bundle_id)
            all_bundle_pool_config_hashes = model_registry.compute_bundle_pool_config_hashes()
            bundle_pool_config_hashes = {
                bundle_id: all_bundle_pool_config_hashes.get(bundle_id, {}) for bundle_id in affected_bundles
            }
            model_pool = model_registry.get_model_pool_name(model_id)
            bundle_adapters = model_registry.get_bundle_adapters(affected_bundles)

            nats_publish_failed = False
            partial_publish_failed_bundles: list[str] = []
            if nats_publisher and nats_publisher.connected and changed:
                try:
                    await _await_committed(
                        nats_publisher.publish_config_notification(
                            model_id=model_id,
                            profiles_added=created_profiles,
                            affected_bundles=affected_bundles,
                            bundle_config_hashes=bundle_config_hashes,
                            epoch=epoch,
                            model_config_yaml=config_yaml,
                            model_pool=model_pool,
                            bundle_pool_config_hashes=bundle_pool_config_hashes,
                            bundle_adapters=bundle_adapters,
                            surfaces=model_registry.get_model_surfaces(model_id),
                        )
                    )
                except PartialPublishError as e:
                    logger.exception(
                        "Partial NATS publish for model %s: %s/%s bundles failed: %s",
                        model_id,
                        len(e.failed_bundles),
                        e.total,
                        e.failed_bundles,
                    )
                    nats_publish_failed = True
                    partial_publish_failed_bundles = e.failed_bundles
                except Exception:
                    logger.exception("Failed to publish NATS notification for model %s", model_id)
                    nats_publish_failed = True

        router_id = nats_publisher.router_id if nats_publisher else "standalone"
        warnings = _incomplete_warning(model_registry.get_full_config(model_id))
        if partial_publish_failed_bundles:
            warnings.append(
                "nats_publish_partial: Config persisted but NATS notification failed for bundle(s) "
                f"{partial_publish_failed_bundles}. Workers on those bundles will stay on the previous "
                "epoch until the gateway's periodic epoch poll triggers a re-export."
            )
        elif nats_publish_failed:
            warnings.append(
                "nats_publish_failed: Config persisted but NATS notification failed. Workers may not be updated."
            )

        profile_bundles = model_registry.get_model_profile_bundles(model_id, set(created_profiles))
        routable_bundles_by_profile = {}
        for profile_name in created_profiles:
            routable_bundles_by_profile[profile_name] = profile_bundles.get(profile_name, [])

        status_code = 201 if created_profiles else 200
        response_body: dict[str, Any] = {
            "model_id": model_id,
            "created_profiles": created_profiles,
            "existing_profiles_skipped": skipped_profiles,
            "warnings": warnings,
            "routable_bundles_by_profile": routable_bundles_by_profile,
            "router_id": router_id,
        }

        response_json = json_codec.dumps(response_body).decode()

        if idempotency_key and idem is not None:
            await _await_committed(idem.lock.acquire())
            try:
                idem.cache[idempotency_key] = (status_code, response_json, body_hash)
                idem.cache.move_to_end(idempotency_key)
                while len(idem.cache) > _MAX_IDEMPOTENCY_CACHE_SIZE:
                    idem.cache.popitem(last=False)
                if owner_in_flight is not None:
                    owner_in_flight.succeeded = True
                    if idem.in_flight.get(idempotency_key) is owner_in_flight:
                        idem.in_flight.pop(idempotency_key, None)
                    owner_in_flight.event.set()
            finally:
                idem.lock.release()

    except (Exception, asyncio.CancelledError) as e:
        # Clean up in-flight marker on any error so waiters aren't stuck forever
        if idempotency_key and idem is not None and owner_in_flight is not None:
            await _await_committed(idem.lock.acquire())
            try:
                owner_in_flight.exception = e
                if idem.in_flight.get(idempotency_key) is owner_in_flight:
                    idem.in_flight.pop(idempotency_key, None)
                owner_in_flight.event.set()
            finally:
                idem.lock.release()
        raise

    # Emit audit log
    elapsed_ms = (time.monotonic() - start_time) * 1000
    _emit_audit_log(
        request,
        event="config.add_model",
        status=status_code,
        model=model_id,
        latency_ms=round(elapsed_ms, 2),
        body_bytes=len(body),
    )

    if cancellation_deferred:
        raise asyncio.CancelledError

    return Response(
        content=response_json,
        status_code=status_code,
        media_type="application/json",
    )


def _canonical_config_for_compare(config: dict[str, Any]) -> Any:
    """A stable JSON-comparable form of a model config for unchanged detection.

    Sorts keys at every level so two YAML documents that differ only in key
    order / whitespace compare equal — the PUT no-op gate must not churn the
    epoch just because the serializer reordered a mapping. A config holding a
    NaN or infinity, which intake now refuses but an older stored config may
    carry, compares unequal to everything, so a PUT can replace it.
    """
    if json_codec.first_non_finite(config) is not None:
        return object()
    return json_codec.dumps(config, sort_keys=True)


@router.put("/models/{model_id:path}")
async def replace_model(request: Request, model_id: str) -> Response:
    """Replace a model's full config — the catalog-convergence write (#1771).

    ``POST /v1/configs/models`` is append-only: a profile that already exists
    with different content is a 409, so it cannot heal a catalog entry whose
    stored YAML has drifted from the current in-repo source (the stale bge-m3
    class that NAKs staging traffic on a ``bundle_config_hash`` mismatch). This
    endpoint REPLACES the stored config wholesale so the catalog converges to
    the source YAML regardless of prior content.

    Same admin write-auth, same ``Idempotency-Key`` semantics, and the same
    increment-epoch -> persist -> mutate-registry -> publish ordering (under the
    per-app write lock) as ``add_model``. Unchanged content is a genuine no-op:
    it neither bumps the epoch nor publishes, so a re-sync of an already-current
    catalog produces no churn. It only brings an already stored document in line
    with the body, where the two differ.
    """
    _check_write_auth(request)
    start_time = time.monotonic()

    model_registry = _require_model_registry(request)
    nats_publisher: NatsPublisher | None = getattr(request.app.state, "nats_publisher", None)
    config_store: ConfigStore | None = getattr(request.app.state, "config_store", None)

    _validate_model_id(model_id)

    if nats_publisher and not nats_publisher.connected:
        raise HTTPException(
            status_code=503,
            detail={"error": "nats_unavailable", "message": "NATS not connected -- cannot distribute config changes."},
        )

    body = await _read_capped_body(
        request, _MAX_CONFIG_BODY_BYTES, f"Config body exceeds {_MAX_CONFIG_BODY_BYTES} bytes limit."
    )

    idempotency_key = request.headers.get("Idempotency-Key")
    # Fold the request TARGET (method + model path) into the fingerprint: the
    # idempotency cache is application-wide, so two PUTs to different model paths
    # that share a key and an identical body (e.g. a body omitting sie_id) would
    # otherwise replay the first response and never write the second model.
    body_hash = hashlib.sha256(b"PUT\0" + model_id.encode("utf-8") + b"\0" + body).hexdigest()
    idem = _get_idempotency_state(request.app.state) if idempotency_key else None
    owner_in_flight: _IdempotencyInFlight | None = None
    if idempotency_key and idem is not None:
        replay, owner_in_flight = await _idempotency_claim(idem, idempotency_key, body_hash)
        if replay is not None:
            return replay

    cancellation_deferred = False

    async def _await_committed(awaitable: Any) -> Any:
        nonlocal cancellation_deferred
        task = asyncio.ensure_future(awaitable)
        while True:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                current_task = asyncio.current_task()
                if current_task is None or not current_task.cancelling():
                    raise
                cancellation_deferred = True
                while current_task.cancelling():
                    current_task.uncancel()
                if task.done():
                    return task.result()

    try:
        try:
            config = _load_request_yaml(body.decode())
        except UnicodeDecodeError as e:
            raise HTTPException(
                status_code=400,
                detail={"error": "parse_error", "message": f"Body is not valid UTF-8: {e.reason} at byte {e.start}"},
            ) from e
        except yaml.YAMLError as e:
            raise HTTPException(
                status_code=400,
                detail={"error": "parse_error", "message": f"Invalid YAML: {e}"},
            ) from e

        if not isinstance(config, dict):
            raise HTTPException(
                status_code=400,
                detail={"error": "parse_error", "message": "Expected YAML mapping at top level"},
            )
        _reject_values_json_cannot_carry(config)
        _reject_worker_schema_errors(config)

        body_sie_id = config.get("sie_id")
        if body_sie_id and body_sie_id != model_id:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "model_id_mismatch",
                    "message": f"Body sie_id {body_sie_id!r} does not match path model id {model_id!r}.",
                },
            )
        config.setdefault("sie_id", model_id)
        _validate_model_id(config["sie_id"])

        write_lock = _get_write_lock(request.app.state)
        async with write_lock:
            aliases = await _current_aliases(model_registry, config_store)
            _reject_alias_shadowing(aliases, model_id)
            # Validate WITHOUT the append-only conflict gate — replace is
            # deliberate — so a malformed/unroutable body is still rejected.
            try:
                model_registry.validate_model_config_replacement(config)
            except ValueError as e:
                raise HTTPException(
                    status_code=422,
                    detail={"error": "validation_error", "details": [{"message": str(e)}]},
                ) from e
            written_profiles = config.get("profiles") or {}
            _reject_undeclared_upstreams(config["sie_id"], written_profiles, written_profiles)
            existing_full = model_registry.get_full_config(model_id)

            # Unchanged-content no-op: compare the incoming config against the
            # registry's current merged config. Equal => no epoch bump, no
            # publish (a re-sync of an already-current catalog stays quiet).
            changed = existing_full is None or _canonical_config_for_compare(
                existing_full
            ) != _canonical_config_for_compare(config)

            affected_bundles: list[str] = []
            epoch = 0
            config_yaml = ""
            if changed:
                broken_aliases = _aliases_broken_by_replacement(
                    model_registry, aliases, model_id, existing_full or {}, config
                )
                if broken_aliases:
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "error": "model_aliased",
                            "model_id": model_id,
                            "aliases": broken_aliases,
                            "message": (
                                "The replacement may remove or redirect an alias target, or leave its LoRA name "
                                "standing for two LoRAs. Move the aliases first."
                            ),
                        },
                    )
                # The registry takes this config as it is, sie_id included.
                config_yaml = _replacement_yaml(config)
                # Persist FIRST (disk is source of truth on restart), then mutate.
                if config_store:
                    # Before the model, as in add_model.
                    epoch = await _await_committed(asyncio.to_thread(config_store.increment_epoch))
                    await _await_committed(asyncio.to_thread(config_store.write_model, model_id, config_yaml))
                try:
                    affected_bundles = model_registry.replace_model_config(config)
                except ValueError as e:  # pragma: no cover -- validated above
                    raise HTTPException(
                        status_code=422,
                        detail={"error": "validation_error", "details": [{"message": str(e)}]},
                    ) from e
                # The delta carries the model the registry holds and hashes, as in add_model.
                merged = model_registry.get_full_config(model_id)
                if merged is not None:
                    config_yaml = _dump_stored_config(merged)

                await _await_committed(asyncio.to_thread(_update_models_gauge, model_registry, config_store))
            elif config_store:
                # Nothing to send, but a document that an append or an older version
                # stored must from now on give exactly this model after a restart.
                stored_yaml = await _await_committed(asyncio.to_thread(config_store.read_model, model_id))
                if stored_yaml and stored_yaml != (config_yaml := _replacement_yaml(config)):
                    await _await_committed(asyncio.to_thread(config_store.write_model, model_id, config_yaml))

            bundle_config_hashes = {}
            for bundle_id in affected_bundles:
                bundle_config_hashes[bundle_id] = model_registry.compute_bundle_config_hash(bundle_id)
            all_bundle_pool_config_hashes = model_registry.compute_bundle_pool_config_hashes()
            bundle_pool_config_hashes = {
                bundle_id: all_bundle_pool_config_hashes.get(bundle_id, {}) for bundle_id in affected_bundles
            }
            model_pool = model_registry.get_model_pool_name(model_id)
            bundle_adapters = model_registry.get_bundle_adapters(affected_bundles)

            nats_publish_failed = False
            partial_publish_failed_bundles: list[str] = []
            if changed and nats_publisher and nats_publisher.connected and affected_bundles:
                try:
                    await _await_committed(
                        nats_publisher.publish_config_notification(
                            model_id=model_id,
                            profiles_added=sorted(model_registry.get_model_profile_names(model_id)),
                            affected_bundles=affected_bundles,
                            bundle_config_hashes=bundle_config_hashes,
                            epoch=epoch,
                            model_config_yaml=config_yaml,
                            model_pool=model_pool,
                            bundle_pool_config_hashes=bundle_pool_config_hashes,
                            bundle_adapters=bundle_adapters,
                            surfaces=model_registry.get_model_surfaces(model_id),
                        )
                    )
                except PartialPublishError as e:
                    logger.exception(
                        "Partial NATS publish for replaced model %s: %s/%s bundles failed: %s",
                        model_id,
                        len(e.failed_bundles),
                        e.total,
                        e.failed_bundles,
                    )
                    nats_publish_failed = True
                    partial_publish_failed_bundles = e.failed_bundles
                except Exception:
                    logger.exception("Failed to publish NATS notification for replaced model %s", model_id)
                    nats_publish_failed = True

        router_id = nats_publisher.router_id if nats_publisher else "standalone"
        warnings = _incomplete_warning(model_registry.get_full_config(model_id))
        if partial_publish_failed_bundles:
            warnings.append(
                "nats_publish_partial: Config persisted but NATS notification failed for bundle(s) "
                f"{partial_publish_failed_bundles}. Workers on those bundles will stay on the previous "
                "epoch until the gateway's periodic epoch poll triggers a re-export."
            )
        elif nats_publish_failed:
            warnings.append(
                "nats_publish_failed: Config persisted but NATS notification failed. Workers may not be updated."
            )

        response_body: dict[str, Any] = {
            "model_id": model_id,
            "replaced": changed,
            "unchanged": not changed,
            "affected_bundles": affected_bundles,
            "warnings": warnings,
            "router_id": router_id,
        }
        response_json = json_codec.dumps(response_body).decode()
        status_code = 200

        if idempotency_key and idem is not None and owner_in_flight is not None:
            await _await_committed(idem.lock.acquire())
            try:
                idem.cache[idempotency_key] = (status_code, response_json, body_hash)
                idem.cache.move_to_end(idempotency_key)
                while len(idem.cache) > _MAX_IDEMPOTENCY_CACHE_SIZE:
                    idem.cache.popitem(last=False)
                owner_in_flight.succeeded = True
                if idem.in_flight.get(idempotency_key) is owner_in_flight:
                    idem.in_flight.pop(idempotency_key, None)
                owner_in_flight.event.set()
            finally:
                idem.lock.release()

    except (Exception, asyncio.CancelledError) as e:
        if idempotency_key and idem is not None and owner_in_flight is not None:
            await _await_committed(idem.lock.acquire())
            try:
                owner_in_flight.exception = e
                if idem.in_flight.get(idempotency_key) is owner_in_flight:
                    idem.in_flight.pop(idempotency_key, None)
                owner_in_flight.event.set()
            finally:
                idem.lock.release()
        raise

    elapsed_ms = (time.monotonic() - start_time) * 1000
    _emit_audit_log(
        request,
        event="config.replace_model",
        status=status_code,
        model=model_id,
        latency_ms=round(elapsed_ms, 2),
        body_bytes=len(body),
    )

    if cancellation_deferred:
        raise asyncio.CancelledError

    return Response(content=response_json, status_code=status_code, media_type="application/json")


@router.delete("/models/{model_id:path}")
async def delete_model(request: Request, model_id: str) -> Response:
    """Delete one API-persisted model config.

    Deletion is admin-authenticated, idempotent, and serialized with every
    other config write/export. The epoch is raised first, then the durable
    store is changed, and the live registry last. A baked filesystem config is never
    deleted; removing an API override reveals that baseline immediately.

    Model removal is distributed through the authoritative epoch/export path
    rather than the additive NATS delta, whose wire contract cannot express a
    tombstone. Gateways and worker sidecars already treat full export as the
    correctness path and replace their catalog from it.
    """
    _check_write_auth(request)
    start_time = time.monotonic()
    _validate_model_id(model_id)

    model_registry = _require_model_registry(request)
    config_store: ConfigStore | None = getattr(request.app.state, "config_store", None)
    if config_store is None:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "config_store_required",
                "message": "Model deletion requires a durable ConfigStore; filesystem model files are immutable.",
            },
        )

    idempotency_key = request.headers.get("Idempotency-Key")
    body_hash = hashlib.sha256(b"DELETE\0" + model_id.encode("utf-8")).hexdigest()
    idem = _get_idempotency_state(request.app.state) if idempotency_key else None
    owner_in_flight: _IdempotencyInFlight | None = None
    if idempotency_key and idem is not None:
        replay, owner_in_flight = await _idempotency_claim(idem, idempotency_key, body_hash)
        if replay is not None:
            return replay

    cancellation_deferred = False

    async def _await_committed(awaitable: Any) -> Any:
        nonlocal cancellation_deferred
        task = asyncio.ensure_future(awaitable)
        while True:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                current_task = asyncio.current_task()
                if current_task is None or not current_task.cancelling():
                    raise
                cancellation_deferred = True
                while current_task.cancelling():
                    current_task.uncancel()
                if task.done():
                    return task.result()

    try:
        write_lock = _get_write_lock(request.app.state)
        async with write_lock:
            aliases = await _current_aliases(model_registry, config_store)
            targets = _alias_catalog_models(model_registry, aliases)
            aliased_by = sorted(alias for alias, owner in targets.items() if owner.lower() == model_id.lower())
            if aliased_by:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "model_aliased",
                        "model_id": model_id,
                        "aliases": aliased_by,
                        "message": "Move or delete the aliases that point at this model before deleting it.",
                    },
                )
            fallback_config: dict[str, Any] | None = None
            fallback_yaml = await asyncio.to_thread(
                _load_filesystem_yaml,
                model_registry.models_dir,
                model_id,
            )
            if fallback_yaml is not None:
                try:
                    parsed_fallback = yaml.safe_load(fallback_yaml)
                except yaml.YAMLError as exc:
                    raise HTTPException(
                        status_code=500,
                        detail={
                            "error": "filesystem_fallback_invalid",
                            "message": f"Filesystem fallback for {model_id!r} is invalid YAML.",
                        },
                    ) from exc
                if not isinstance(parsed_fallback, dict):
                    raise HTTPException(
                        status_code=500,
                        detail={
                            "error": "filesystem_fallback_invalid",
                            "message": f"Filesystem fallback for {model_id!r} is not a YAML mapping.",
                        },
                    )
                fallback_id = parsed_fallback.get("sie_id") or parsed_fallback.get("name")
                if fallback_id != model_id:
                    raise HTTPException(
                        status_code=500,
                        detail={
                            "error": "filesystem_fallback_mismatch",
                            "message": f"Filesystem fallback identity does not match {model_id!r}.",
                        },
                    )
                parsed_fallback["sie_id"] = model_id
                try:
                    model_registry.validate_model_config_replacement(parsed_fallback)
                except ValueError as exc:
                    raise HTTPException(
                        status_code=500,
                        detail={
                            "error": "filesystem_fallback_invalid",
                            "message": f"Filesystem fallback for {model_id!r} is not routable.",
                        },
                    ) from exc
                fallback_config = parsed_fallback

            # Before the deletion, as in add_model.
            stored = await asyncio.to_thread(config_store.has_model, model_id)
            next_epoch = config_store.increment_epoch if stored else config_store.read_epoch
            epoch = await _await_committed(asyncio.to_thread(next_epoch))
            deleted = await _await_committed(asyncio.to_thread(config_store.delete_model, model_id))
            affected_bundles: list[str] = []
            if deleted:
                affected_bundles = model_registry.remove_model_config(
                    model_id,
                    fallback_config=fallback_config,
                )

                await _await_committed(asyncio.to_thread(_update_models_gauge, model_registry, config_store))

        response_body: dict[str, Any] = {
            "model_id": model_id,
            "deleted": deleted,
            "unchanged": not deleted,
            "fallback": "filesystem" if deleted and fallback_config is not None else None,
            "affected_bundles": affected_bundles,
            "epoch": epoch,
            "distribution": "epoch_export",
        }
        response_json = json_codec.dumps(response_body).decode()
        status_code = 200

        if idempotency_key and idem is not None and owner_in_flight is not None:
            await _await_committed(idem.lock.acquire())
            try:
                idem.cache[idempotency_key] = (status_code, response_json, body_hash)
                idem.cache.move_to_end(idempotency_key)
                while len(idem.cache) > _MAX_IDEMPOTENCY_CACHE_SIZE:
                    idem.cache.popitem(last=False)
                owner_in_flight.succeeded = True
                if idem.in_flight.get(idempotency_key) is owner_in_flight:
                    idem.in_flight.pop(idempotency_key, None)
                owner_in_flight.event.set()
            finally:
                idem.lock.release()

    except (Exception, asyncio.CancelledError) as exc:
        if idempotency_key and idem is not None and owner_in_flight is not None:
            await _await_committed(idem.lock.acquire())
            try:
                owner_in_flight.exception = exc
                if idem.in_flight.get(idempotency_key) is owner_in_flight:
                    idem.in_flight.pop(idempotency_key, None)
                owner_in_flight.event.set()
            finally:
                idem.lock.release()
        raise

    elapsed_ms = (time.monotonic() - start_time) * 1000
    _emit_audit_log(
        request,
        event="config.delete_model",
        status=status_code,
        model=model_id,
        latency_ms=round(elapsed_ms, 2),
        body_bytes=0,
    )

    if cancellation_deferred:
        raise asyncio.CancelledError

    return Response(content=response_json, status_code=status_code, media_type="application/json")


def _normalize_alias(alias: str) -> str:
    normalized = alias.strip().lower()
    if (
        len(normalized) > _MAX_ALIAS_LENGTH
        or ".." in normalized
        or "__" in normalized
        or not _ALIAS_PATTERN.fullmatch(normalized)
    ):
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_alias",
                "message": (
                    "Alias must start with a letter or digit and contain only letters, digits, "
                    "'.', '_', '/' and '-', without '..' or '__'."
                ),
            },
        )
    return normalized


async def _current_aliases(model_registry: ModelRegistry, config_store: ConfigStore | None) -> dict[str, str]:
    """The authoritative alias map, installed in the registry. Call under the write lock.

    With a store, the stored map is authoritative: the registry misses stored
    aliases when a restore failed or was not requested, so it is brought in
    line here. An unreadable store refuses the write that needs the map.
    """
    if config_store is None:
        return model_registry.get_model_aliases()
    try:
        stored = await asyncio.to_thread(config_store.read_aliases)
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail={"error": "aliases_unavailable", "message": f"Stored model aliases are unreadable: {e}"},
        ) from e
    if stored != model_registry.get_model_aliases():
        model_registry.replace_model_aliases(stored)
    return stored


def _reject_alias_shadowing(aliases: dict[str, str], model_id: str) -> None:
    """Refuse a model id that names an alias: the gateway resolves a model id first."""
    if model_id.strip().lower() in aliases:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "model_id_is_alias",
                "model_id": model_id,
                "message": f"'{model_id}' is a model alias; delete the alias before publishing a model with its name.",
            },
        )


def _split_alias_target(target: str) -> tuple[str, str | None]:
    """The model spec of an alias target and the LoRA it selects, if any."""
    spec, separator, lora = target.partition(_ALIAS_LORA_SEPARATOR)
    return spec, lora if separator else None


def _alias_catalog_models(model_registry: ModelRegistry, aliases: dict[str, str]) -> dict[str, str]:
    """Map each alias to the catalog model that owns its serving route."""
    found = {}
    for alias, target in aliases.items():
        try:
            _bundle, model_name = parse_model_spec(_split_alias_target(target)[0])
        except ValueError:
            continue
        found[alias] = model_registry.get_catalog_model_name(model_name)
    return found


def _aliases_displaced_by_routes(
    model_registry: ModelRegistry, aliases: dict[str, str], model_id: str, profile_names: Iterable[str]
) -> list[str]:
    """Aliases displaced by a new route or by the gateway rebuilding the model variants."""
    routes = {model_id.lower()} | {f"{model_id}:{name}".lower() for name in profile_names if name != "default"}
    displaced = []
    for alias, owner in _alias_catalog_models(model_registry, aliases).items():
        if owner.lower() == model_id.lower():
            continue
        # Both append and replacement deltas rebuild every route under this prefix.
        if owner.lower().startswith(f"{model_id.lower()}:"):
            displaced.append(alias)
            continue
        target_name = parse_model_spec(_split_alias_target(aliases[alias])[0])[1]
        if target_name.lower() in routes and owner.lower() != target_name.lower():
            displaced.append(alias)
    return sorted(displaced)


def _aliases_broken_by_replacement(
    model_registry: ModelRegistry,
    aliases: dict[str, str],
    model_id: str,
    current: dict[str, Any],
    config: dict[str, Any],
) -> list[str]:
    """Aliases that would lose their route or select a different generation LoRA.

    A bare ``model_id`` target routes through the ``default`` profile.
    Gateway deltas rebuild every route under ``model_id:``, including
    independent catalog entries sharing that prefix.
    """
    profile_names = [str(name) for name in (config.get("profiles") or {})]
    # The registry inserts sorted variants into its lowercase lookup, skipping the bare route.
    declared = {name.lower(): name for name in sorted(profile_names) if name != "default"}
    displaced = set(_aliases_displaced_by_routes(model_registry, aliases, model_id, profile_names))
    # Write IDs are exact keys, but serving routes resolve case-insensitively.
    current_by_owner = {model_id: current}
    broken = []
    for alias, owner in _alias_catalog_models(model_registry, aliases).items():
        if alias in displaced:
            broken.append(alias)
            continue
        if owner.lower() != model_id.lower():
            continue
        spec, lora = _split_alias_target(aliases[alias])
        name = parse_model_spec(spec)[1]
        if name.lower() == model_id.lower():
            # The bare id routes only through the profile named exactly `default`.
            current_profile = "default"
            profile = "default" if "default" in profile_names else None
        else:
            (current_profile,) = model_registry.get_route_profile_names(name)
            profile = declared.get(current_profile.lower())
        if lora is not None and owner not in current_by_owner:
            current_by_owner[owner] = model_registry.get_full_config(owner) or {}
        if profile is None or (
            lora is not None
            and (
                lora not in selectable_loras(config, profile)
                or redirects_generation_lora(current_by_owner[owner], config, current_profile, profile, lora)
            )
        ):
            broken.append(alias)
    return sorted(broken)


def _validate_alias_target(model_registry: ModelRegistry, alias: str, target: str) -> None:
    """Refuse an alias that a model id shadows or whose target does not resolve."""
    if model_registry.model_exists(alias):
        raise HTTPException(
            status_code=409,
            detail={
                "error": "alias_conflicts_with_model",
                "alias": alias,
                "message": f"'{alias}' is a model id; a model id always resolves before an alias.",
            },
        )
    spec, lora = _split_alias_target(target)
    try:
        bundle_override, model_name = parse_model_spec(spec)
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_model_spec", "message": str(e)},
        ) from e
    try:
        model_registry.resolve_bundle(model_name, bundle_override)
    except ModelNotFoundError as e:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "alias_target_not_found",
                "target": target,
                "message": f"Alias target model '{model_name}' is not routable in the catalog.",
            },
        ) from e
    except BundleConflictError as e:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "alias_target_bundle_conflict",
                "target": target,
                "compatible_bundles": e.compatible_bundles,
                "message": str(e),
            },
        ) from e
    if lora is not None:
        _validate_alias_lora(model_registry, target, model_name, lora)


def _validate_alias_lora(model_registry: ModelRegistry, target: str, model_name: str, lora: str) -> None:
    """Refuse a LoRA that requests to the alias's target could not select."""
    model_id = model_registry.get_catalog_model_name(model_name)
    if model_name.lower() == model_id.lower():
        profile = "default"
    else:
        (profile,) = model_registry.get_route_profile_names(model_name)
    selectable = selectable_loras(model_registry.get_full_config(model_id) or {}, profile)
    if lora not in selectable or not _ALIAS_LORA_PATTERN.fullmatch(lora):
        raise HTTPException(
            status_code=422,
            detail={
                "error": "alias_lora_not_declared",
                "target": target,
                "lora_adapters": sorted(name for name in selectable if _ALIAS_LORA_PATTERN.fullmatch(name)),
                "message": f"Profile '{profile}' of model '{model_id}' declares no LoRA '{lora}' an alias can select.",
            },
        )


@router.get("/aliases")
async def list_aliases(request: Request) -> dict[str, Any]:
    """List the model aliases this control plane distributes to gateways."""
    _check_read_auth(request)
    model_registry = _require_model_registry(request)
    return {"aliases": dict(sorted(model_registry.get_model_aliases().items()))}


async def _write_alias(request: Request, alias: str, target: str | None, *, event: str, body_bytes: int) -> Response:
    """Set (``target`` given) or remove (``target`` None) one alias under the write lock.

    The epoch is bumped first, then the alias map is persisted and installed in
    the registry. Gateways pick the change up through the epoch/export path
    (and the ``model_aliases_hash`` fingerprint on ``/epoch`` when no store
    keeps an epoch); there is no NATS delta for aliases.
    """
    start_time = time.monotonic()
    model_registry = _require_model_registry(request)
    config_store: ConfigStore | None = getattr(request.app.state, "config_store", None)

    def commit(aliases: dict[str, str]) -> int:
        epoch = 0
        if config_store:
            epoch = config_store.increment_epoch()
            config_store.write_aliases(aliases)
        model_registry.replace_model_aliases(aliases)
        return epoch

    async with _get_write_lock(request.app.state):
        if target is not None:
            _validate_alias_target(model_registry, alias, target)
        aliases = dict(await _current_aliases(model_registry, config_store))
        previous = aliases.get(alias)
        changed = previous != target
        if changed and previous is None and len(aliases) >= _MAX_ALIASES:
            raise HTTPException(
                status_code=422,
                detail={"error": "too_many_aliases", "message": f"At most {_MAX_ALIASES} model aliases are stored."},
            )
        if changed:
            if target is None:
                aliases.pop(alias, None)
            else:
                aliases[alias] = target
            # Bump the epoch, persist and install as one unit: a cancelled
            # request must not leave the store ahead of the live registry.
            committing = asyncio.ensure_future(asyncio.to_thread(commit, aliases))
            try:
                epoch = await asyncio.shield(committing)
            except asyncio.CancelledError:
                await asyncio.wait({committing})
                raise
        else:
            epoch = await asyncio.to_thread(config_store.read_epoch) if config_store else 0
        model_aliases_hash = model_registry.compute_model_aliases_hash()

    response_body: dict[str, Any] = {
        "alias": alias,
        "target": target,
        "previous_target": previous,
        "changed": changed,
        "epoch": epoch,
        "model_aliases_hash": model_aliases_hash,
        "distribution": "epoch_export",
    }
    _emit_audit_log(
        request,
        event=event,
        status=200,
        model=alias,
        latency_ms=round((time.monotonic() - start_time) * 1000, 2),
        body_bytes=body_bytes,
    )
    return Response(content=json_codec.dumps(response_body), status_code=200, media_type="application/json")


@router.put("/aliases/{alias:path}")
async def put_alias(request: Request, alias: str) -> Response:
    """Point a model alias at a target model spec, creating or moving it.

    The body is a YAML or JSON mapping with one key, ``target``: a model id, a
    ``model:profile`` variant or a ``bundle:/model`` spec that resolves in the
    catalog, optionally followed by ``?lora=<name>`` for a LoRA that its profile
    declares. Writing the current target again is a no-op that keeps the epoch.
    """
    _check_write_auth(request)
    return await _audited_alias_write(request, alias, "config.put_alias", _put_alias(request, alias))


async def _audited_alias_write(request: Request, alias: str, event: str, write: Any) -> Response:
    """Await an alias write, auditing a refusal with its status as model writes do."""
    start_time = time.monotonic()
    try:
        return await write
    except HTTPException as e:
        _emit_audit_log(
            request,
            event=event,
            status=e.status_code,
            model=alias,
            latency_ms=round((time.monotonic() - start_time) * 1000, 2),
        )
        raise


async def _put_alias(request: Request, alias: str) -> Response:
    normalized = _normalize_alias(alias)
    body = await _read_capped_body(request, _MAX_ALIAS_BODY_BYTES, f"Alias body exceeds {_MAX_ALIAS_BODY_BYTES} bytes.")
    try:
        parsed = _load_request_yaml(body.decode()) if body else None
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise HTTPException(
            status_code=400,
            detail={"error": "parse_error", "message": f"Invalid YAML: {e}"},
        ) from e
    target = parsed.get("target") if isinstance(parsed, dict) and set(parsed) == {"target"} else None
    if not isinstance(target, str) or not target.strip():
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_alias_body", "message": "Body must be a mapping with exactly one key, 'target'."},
        )
    return await _write_alias(request, normalized, target.strip(), event="config.put_alias", body_bytes=len(body))


@router.delete("/aliases/{alias:path}")
async def delete_alias(request: Request, alias: str) -> Response:
    """Remove a model alias. Removing an absent alias is a no-op."""
    _check_write_auth(request)

    async def delete() -> Response:
        return await _write_alias(request, _normalize_alias(alias), None, event="config.delete_alias", body_bytes=0)

    return await _audited_alias_write(request, alias, "config.delete_alias", delete())


@router.post("/resolve")
async def resolve_config(request: Request) -> Response:
    """Resolve a model spec to its bundle and routing info.

    Accepts a JSON body with 'model' (required) and optional 'bundle' override.
    Returns the resolved bundle, compatible bundles, and profile names.
    """
    _check_read_auth(request)
    model_registry = _require_model_registry(request)

    body = await _read_capped_body(
        request, _MAX_RESOLVE_BODY_BYTES, f"Resolve body exceeds {_MAX_RESOLVE_BODY_BYTES} bytes limit."
    )
    try:
        data = json_codec.loads(body) if body else {}
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=400,
            detail={"error": "parse_error", "message": f"Invalid JSON: {e}"},
        ) from e
    if not isinstance(data, dict):
        raise HTTPException(
            status_code=400,
            detail={"error": "parse_error", "message": "Expected a JSON object"},
        )

    model_spec = data.get("model", "")
    if not model_spec:
        raise HTTPException(
            status_code=400,
            detail={"error": "missing_field", "message": "'model' field is required"},
        )
    bundle_field = data.get("bundle")
    if not isinstance(model_spec, str) or not (bundle_field is None or isinstance(bundle_field, str)):
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_model_spec", "message": "'model' must be a string and 'bundle' a string or null"},
        )

    try:
        bundle_override, model_name = parse_model_spec(model_spec)
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_model_spec", "message": str(e)},
        ) from e

    # As in the gateway, a model id wins over an alias, and a bundle in 'model' over the alias's,
    # which wins over the 'bundle' field.
    if not model_registry.model_exists(model_name):
        target = model_registry.get_model_aliases().get(model_name.lower())
        if target is not None:
            alias_bundle, model_name = parse_model_spec(_split_alias_target(target)[0])
            bundle_override = bundle_override or alias_bundle

    # Allow explicit bundle override from request body
    if not bundle_override:
        bundle_override = bundle_field

    try:
        resolved_bundle = model_registry.resolve_bundle(model_name, bundle_override)
    except ModelNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail={"error": "model_not_found", "model": model_name, "message": str(e)},
        ) from e
    except BundleConflictError as e:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "bundle_conflict",
                "model": model_name,
                "bundle": e.bundle,
                "compatible_bundles": e.compatible_bundles,
                "message": str(e),
            },
        ) from e

    model_info = model_registry.get_model_info(model_name)
    profile_names = sorted(model_registry.get_model_profile_names(model_name))

    result: dict[str, Any] = {
        "model": model_name,
        "resolved_bundle": resolved_bundle,
        "compatible_bundles": model_info.bundles if model_info else [resolved_bundle],
        "profiles": profile_names,
    }

    return Response(
        content=json_codec.dumps(result),
        status_code=200,
        media_type="application/json",
    )


@router.get("/bundles")
async def list_bundles(request: Request) -> dict[str, Any]:
    """List all known bundles."""
    _check_read_auth(request)
    model_registry = _require_model_registry(request)

    bundles = []
    for bundle_name in model_registry.list_bundles():
        info = model_registry.get_bundle_info(bundle_name)
        if not info:
            continue

        bundles.append(
            {
                "bundle_id": info.name,
                "engine": info.engine,
                "priority": info.priority,
                "adapter_count": len(info.adapters),
                "source": "filesystem",
            }
        )

    return {"bundles": bundles}


@router.get("/bundles/{bundle_id}")
async def get_bundle(request: Request, bundle_id: str) -> Response:
    """Return bundle metadata YAML."""
    _check_read_auth(request)
    model_registry = _require_model_registry(request)

    info = model_registry.get_bundle_info(bundle_id)
    if not info:
        raise HTTPException(
            status_code=404,
            detail={"error": "bundle_not_found", "bundle_id": bundle_id},
        )

    data = {
        "name": info.name,
        "engine": info.engine,
        "priority": info.priority,
        "source": "filesystem",
        "adapters": info.adapters,
    }
    return Response(content=yaml.safe_dump(data, default_flow_style=False), media_type="application/x-yaml")


@router.get("/epoch")
async def latest_epoch(request: Request) -> dict[str, int | str]:
    """Return the current config epoch counter and control-plane fingerprints.

    Lightweight complement to `GET /v1/configs/export`. Called periodically
    by the Rust gateway's `state::config_poller` to detect drift on four
    independent axes:

    - ``epoch`` (int, monotonic): bumped on every model-config write. If the
      remote value is ahead of the gateway's local value, the gateway
      triggers a fresh ``/v1/configs/export`` fetch to catch up. Closes the
      NATS Core pub/sub delta-loss gap (pub/sub has no replay, so a
      disconnected gateway could otherwise silently fall behind).
    - ``bundles_hash`` (hex sha256, may be empty): fingerprint over the
      registry's full bundle surface (see ``ModelRegistry.compute_bundles_hash``).
      Bundles are filesystem artifacts baked into this image; their epoch is
      effectively "redeploy time", which the model epoch counter does not
      observe. The gateway re-fetches ``/v1/configs/bundles`` whenever this
      hash changes, independent of the model epoch — without it, a sie-config
      redeploy that adds a bundle would not propagate to the gateway until a
      coincidental model write or a manual gateway restart.
    - ``bundle_config_hashes_hash`` (hex sha256, may be empty): fingerprint
      over the per-bundle config hashes exported by ``/v1/configs/export``
      plus model-level pool ownership. This catches filesystem-baseline or
      no-store config drift where the epoch remains unchanged but workers and
      sie-config agree on a new ``bundle_config_hash`` or model pool
      assignment that stale gateways have not installed yet.
    - ``model_aliases_hash`` (hex sha256, may be empty): fingerprint over
      the model aliases (``ModelRegistry.compute_model_aliases_hash``). The
      gateway compares it with the digest of the aliases it installed and
      re-fetches the export on a mismatch, which also covers no-store
      deployments whose epoch stays at zero.
    - ``adapter_surfaces_hash`` (hex sha256 or a sentinel): fingerprint over
      the adapter surfaces manifest beside the bundles
      (``ModelRegistry.compute_adapter_surfaces_hash``). A gateway re-fetches
      the export when it differs from the value installed with its last
      export, so a manifest-only redeploy reaches running gateways.
      ``compiled-fallback`` when no manifest is loaded, so a later restart
      with one changes it. Empty only without a registry.

    Intentionally uses read auth rather than admin auth — the epoch is a
    monotonic integer counter and the hash is a one-way digest; neither
    reveals anything sensitive and broadening the caller set (SRE tooling,
    monitoring) beyond the admin-token holder keeps operational surface
    cheap.
    """
    _check_read_auth(request)
    config_store: ConfigStore | None = getattr(request.app.state, "config_store", None)
    epoch = (await asyncio.to_thread(config_store.read_epoch)) if config_store else 0
    # Stay tolerant of a missing registry — `/epoch` is the gateway's
    # liveness signal for sie-config and must keep answering even during a
    # registry init failure (see test_epoch_works_without_registry). Empty
    # hashes are documented "nothing to sync" sentinels; the gateway
    # will not trigger a re-fetch in that state.
    model_registry: ModelRegistry | None = getattr(request.app.state, "model_registry", None)
    bundles_hash = model_registry.compute_bundles_hash() if model_registry is not None else ""
    bundle_config_hashes_hash = model_registry.compute_bundle_config_hashes_hash() if model_registry is not None else ""
    model_aliases_hash = model_registry.compute_model_aliases_hash() if model_registry is not None else ""
    adapter_surfaces_hash = model_registry.compute_adapter_surfaces_hash() if model_registry is not None else ""
    return {
        "epoch": epoch,
        "bundles_hash": bundles_hash,
        "bundle_config_hashes_hash": bundle_config_hashes_hash,
        "model_aliases_hash": model_aliases_hash,
        "adapter_surfaces_hash": adapter_surfaces_hash,
    }


@router.get("/export")
async def export_snapshot(request: Request) -> Response:
    """Export full config snapshot for gateway bootstrap.

    Returns a JSON snapshot with all model configs, their raw YAML,
    and the current epoch. Used by the Rust gateway for bootstrap.

    Consistency: this endpoint MUST return a `(epoch, models)` pair that
    corresponds to a real serialization point of the writer. The danger
    case we avoid is `epoch_returned > epoch_actually_reflected_by_models`
    (i.e. "this model was added in epoch E, but the snapshot says we're
    at E+1 and the model is missing from the `models` list"). If that
    escapes to a gateway, the poller will see `remote == local`, log
    "in sync", and silently leave the gateway missing the model forever
    until the next restart or NATS delta.

    We enforce consistency the cheapest way: take the per-app write
    lock around the snapshot. Writers serialize on the same lock so
    the snapshot is always "between writes". Each build blocks writes
    for its duration, so exports first pass a per-app single-flight
    gate: concurrent exports build one at a time and a write waits
    behind at most one build, however many exports are queued.
    Read-path handlers like `/epoch`, `/models`, `/bundles` remain
    fully concurrent.

    Auth: the snapshot carries the same model configs that
    `GET /v1/configs/models/{id}` serves, plus bundle membership, pool names
    and hashes, so gateways and worker sidecars fetch it with the config
    read token (`SIE_CONFIG_READ_TOKEN`). The admin token also works. The
    inference token (`SIE_AUTH_TOKEN`) does not, because each build holds
    the write lock.
    """
    _check_read_auth(request, accept_inference_token=False)
    model_registry = _require_model_registry(request)
    config_store: ConfigStore | None = getattr(request.app.state, "config_store", None)

    export_gate = _get_export_gate(request.app.state)
    write_lock = _get_write_lock(request.app.state)
    async with export_gate, write_lock:
        epoch = (await asyncio.to_thread(config_store.read_epoch)) if config_store else 0
        api_models = set(await asyncio.to_thread(config_store.list_models)) if config_store else set()

        models = []
        for model_name in model_registry.list_models():
            # The registry's model, also for a model in the store or in a file:
            # it is the one the hashes below cover.
            model_config = model_registry.get_full_config(model_name) or {"sie_id": model_name}
            raw_yaml = _dump_stored_config(model_config)

            non_finite = json_codec.first_non_finite(model_config)
            if non_finite is not None:
                # Intake refuses these now, but an older stored or filesystem
                # config may hold one. Export it as null, as meteorjson wrote it.
                logger.warning(
                    "Export writes null for non-finite values in model %s, first at %s",
                    model_name,
                    non_finite,
                )
                sie_metrics.record_export_non_finite()
                model_config = json_codec.non_finite_as_null(model_config)
            models.append(
                {
                    "model_id": model_name,
                    "model_config": model_config,
                    "raw_yaml": raw_yaml,
                    "affected_bundles": model_registry.get_model_export_bundles(model_name),
                    "pool": model_registry.get_model_pool_name(model_name),
                    "source": "api" if model_name in api_models else "filesystem",
                    "surfaces": model_registry.get_model_surfaces(model_name),
                }
            )

        bundle_config_hashes = {
            bundle_id: model_registry.compute_bundle_config_hash(bundle_id)
            for bundle_id in model_registry.list_bundles()
        }
        bundle_pool_config_hashes = model_registry.compute_bundle_pool_config_hashes()
        bundle_adapters = model_registry.get_bundle_adapters()
        model_aliases = dict(sorted(model_registry.get_model_aliases().items()))

    snapshot = {
        "snapshot_version": 1,
        "epoch": epoch,
        "generated_at": datetime.now(UTC).isoformat(),
        "bundle_config_hashes": bundle_config_hashes,
        "bundle_pool_config_hashes": bundle_pool_config_hashes,
        "bundle_adapters": bundle_adapters,
        "models": models,
        "model_aliases": model_aliases,
    }
    return Response(content=json_codec.dumps(snapshot), media_type="application/json")
