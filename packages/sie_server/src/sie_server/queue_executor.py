from __future__ import annotations

import asyncio
import functools
import logging
import os
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import msgspec
import yaml
from sie_sdk._msgpack import packb as pack_msgpack

from sie_server.adapters.errors import InputTooLongError, UpstreamUnavailableError
from sie_server.api.ws import (
    BundleConfigView,
    BundleMetadataUnavailableError,
    bundle_model_is_supported,
    compute_bundle_config_hash_cached,
    compute_bundle_config_view,
)
from sie_server.config.model import ModelConfig, ProfileAdaptiveBatching
from sie_server.config.routing import validate_model_routing
from sie_server.config.upstreams import validate_profile_upstreams
from sie_server.core.encode_pipeline import EncodePipeline, resolve_encode_output_types
from sie_server.core.extract_cost import (
    MAX_EXTRACT_LABELS,
    adapter_extract_item_costs_off_loop,
    build_extract_prepared_items,
    output_schema_shape_error,
)
from sie_server.core.loader import expand_profile_variants
from sie_server.core.oom import is_oom_error
from sie_server.core.pool_isolation import validate_no_legacy_scalar_lora_id
from sie_server.core.prepared import AudioPayload, AudioPreparedItem
from sie_server.core.registry import ModelRegistry
from sie_server.core.runtime_options import merge_runtime_options_with_profile, resolve_peft_lora_options
from sie_server.core.score_cost import build_score_prepared_items_timed
from sie_server.core.timing import RequestTiming
from sie_server.core.worker.handlers.extract import ExtractHandler
from sie_server.core.worker.model_worker import PreformedExtractRequest, PreformedScoreRequest
from sie_server.core.worker.types import LoraLoadFailedError, LoraNotReadyError, WorkerDrainedError
from sie_server.ipc_types import (
    AdaptiveBatchingOverrides,
    ApplyModelConfigRequest,
    ApplyModelConfigResponse,
    BatchOutcome,
    DenseOutput,
    EncodeBatchItem,
    ExtractBatchItem,
    ItemOutcome,
    ModelDescriptor,
    MultivectorOutput,
    ProcessEncodeBatchRequest,
    ProcessExtractBatchRequest,
    ProcessScoreBatchRequest,
    RawOutput,
    ReadinessState,
    ReplaceModelConfigEntry,
    ReplaceModelConfigsRequest,
    ReplaceModelConfigsResponse,
    ScoreBatchItem,
    ScoreOutputRaw,
    SetPinnedModelsRequest,
    SetPinnedModelsResponse,
    SparseOutput,
    UnitCounts,
)
from sie_server.observability.worker_telemetry import (
    worker_telemetry,
    worker_telemetry_enabled,
)
from sie_server.types.inputs import InvalidInputError, InvalidMediaError, Item, LoraSelectionError, decode_item
from sie_server.types.responses import ErrorCode

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Queue-path wire error code
# ---------------------------------------------------------------------------
#
# The queue / sidecar path publishes ``ItemOutcome.error_code`` as a lowercase
# wire string the Rust gateway consumes. The gateway maps any worker code
# outside its stable set to this same ``inference_error`` discriminator (see
# ``stable_code`` in ``handlers/proxy.rs``), so this is the sidecar↔gateway
# contract value — NOT the uppercase ``ErrorCode.INFERENCE_ERROR`` enum, which
# is the *in-process HTTP* surface's generic-failure code. Keep it lowercase
# and keep it here as the single definition every queue-path emitter shares;
# do not "align" it to the HTTP enum or the gateway will fall through to its
# generic arm with a mismatched code.
_INFERENCE_ERROR_CODE: Final[str] = "inference_error"
# Re-encode passes one encode batch may spend isolating malformed input before
# it stops bisecting. Isolation exists for the INPUT-SPECIFIC failure — one
# caller's undecodable video among many healthy requests — which costs about
# 2*log2(R) passes and never comes near this budget. But the same
# ``InvalidInputError`` is also raised by an ENVIRONMENTAL failure: a GPU image
# whose OpenCV wheel is broken fails ``_load_decoder`` for EVERY video-carrying
# request (#2433). Then both halves of every split fail, bisection degenerates
# to ~2R passes, and an image-wide outage multiplies occupancy of the
# single-threaded inference executor at exactly the moment the node is already
# broken. Past this budget the remaining requests get an inference error: they
# were not run again, so nothing says that their own input is wrong.
_MAX_ENCODE_ISOLATION_PASSES: Final[int] = 24
_ERR_NOT_ISOLATED: Final[str] = "The batch held too many invalid inputs to run this request on its own; retry it"
_CANONICAL_AUDIO_SAMPLE_RATE: Final[int] = 16_000
_MAX_AUDIO_CHANNELS: Final[int] = 2
_MIN_AUDIO_SAMPLE_RATE: Final[int] = 8_000
_MAX_AUDIO_SAMPLE_RATE: Final[int] = 48_000
_MAX_AUDIO_DURATION_MS: Final[int] = 12 * 60 * 1_000
_MAX_AUDIO_CANONICAL_SAMPLES: Final[int] = _MAX_AUDIO_DURATION_MS * _CANONICAL_AUDIO_SAMPLE_RATE // 1_000 + 2_048
_AUDIO_CONTAINERS: Final[frozenset[str]] = frozenset({"wav", "mp3", "flac", "ogg", "m4a", "webm"})


# ---------------------------------------------------------------------------
# Rust-side output framing: every adapter that emits typed RawOutput
# ---------------------------------------------------------------------------
#
# Per-request safety rules in ``_maybe_dense_raw_output`` /
# ``_maybe_sparse_raw_output`` / ``_maybe_multivector_raw_output`` emit
# ``RawOutput`` only when the adapter's output is the exact (single-key,
# supported-dtype, well-shaped) form Rust knows how to frame byte-identically;
# everything else still falls back to the legacy
# ``msgpack.packb(_wrap_encode_output(...))`` path.
#
# Safety rules:
#   * Dense: ONLY when the adapter emits a single ``dense`` output key
#     backed by a float32 ``np.ndarray``. Binary / int8 / float16 dense
#     still go through the Python-framed fallback path so nothing
#     regresses.
#   * Sparse: ONLY when the adapter emits a single ``sparse`` output
#     key with int32 indices + float32 values (the
#     ``SparseVector(indices=..., values=...)`` shape every in-tree
#     sparse adapter produces). float16 values fall back.
#   * Multivector: ONLY for a single ``multivector`` output key with
#     a float32/float16 ``[num_tokens, token_dims]`` ndarray. Bit-packed
#     binary multivector (``shape[1] < mv_dim``) falls back.
#   * Score: always eligible — Rust mirrors the Python sort + rank
#     assignment byte-for-byte.
#   * Multi-output items (e.g. dense + sparse in one response) always
#     fall back — the wire contract is one variant per ``RawOutput``.
#   * On any shape error the Rust publisher converts the outcome into
#     ``publish_error_and_ack`` with ``error_code="raw_output_shape_error"``.
#     We never silently drop or mis-frame a request.

# ---------------------------------------------------------------------------
# Tokenizer materialisation
# ---------------------------------------------------------------------------

# Treat ``model_max_length`` ≥ this value as "unset" — HF defaults
# slow tokenizers to ``int(1e30)`` when no cap is declared. Anything
# above 1M tokens is implausible for the encoders we run; the sidecar
# falls back to its own default cap rather than truncating after a
# trillion tokens.
_TOKENIZER_MAX_SEQ_LEN_PLAUSIBILITY_CAP: Final[int] = 1_000_000
#
# The worker-sidecar can't read the adapter's HF cache directly (different
# container in the split-image world; in single-container today it's the
# same FS but the path is hard to discover from the model_id alone). On
# first ``EnsureModelReady`` we write the adapter's ``tokenizer.json``
# to a stable, per-model path inside an emptyDir-equivalent staging
# directory and ship that path to the sidecar in
# ``ModelDescriptor.tokenizer_path``. The sidecar loads from there.
#
# The directory is configurable via ``SIE_TOKENIZER_STAGING_DIR`` for
# the split-container deploy (point both containers at the same
# ``emptyDir`` mount); defaults to ``$TMPDIR/sie-tokenizers`` so unit
# tests and dev shells need no extra config.

_TOKENIZER_STAGING_DIR = Path(
    os.environ.get("SIE_TOKENIZER_STAGING_DIR") or (tempfile.gettempdir() + "/sie-tokenizers")
)


def _safe_model_id_for_path(model_id: str) -> str:
    """Map a HF-style ``org/name`` (or worse, ``Org/Name@revision``) to
    a single filesystem-safe path component. We keep the mapping
    intentionally lossy (no reverse) because the Rust side gets the
    full path back via the descriptor, not by reconstruction.
    """
    return "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "__" for ch in model_id)


def _materialise_tokenizer(model_id: str, tokenizer: Any) -> str | None:
    """Write the canonical ``tokenizer.json`` for ``tokenizer`` to a
    per-model path under :data:`_TOKENIZER_STAGING_DIR` and return the
    absolute path. Returns ``None`` when the tokenizer is a slow (Python)
    tokenizer that doesn't expose a ``backend_tokenizer`` — the sidecar
    cannot fast-path those anyway, so there is no value in materialising
    them.

    Idempotent on repeat invocations: if the target file already exists
    with matching size, we trust the cached descriptor (the per-process
    cache in :class:`QueueExecutor` short-circuits before we get here on
    the steady-state hot path; this routine is the cold-start writer
    plus the cross-process recovery path).

    Concurrency-safe: the temporary file name embeds ``os.getpid()`` so
    two adapter processes (or two threads in the same process taking
    different identity locks) writing the same model's tokenizer don't
    stomp each other's tmp file. POSIX ``rename`` then publishes the
    final ``tokenizer.json`` atomically — readers in the sidecar never
    see a partial write.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None
    try:
        raw = backend.to_str(pretty=False)
    except Exception:  # noqa: BLE001
        logger.debug("materialise_tokenizer: backend_tokenizer.to_str failed for %s", model_id, exc_info=True)
        return None
    # ``to_str`` MUST return ``str`` on a real ``tokenizers.Tokenizer``.
    # Anything else (MagicMock, None, bytes) is treated as "no canonical
    # JSON available" — the sidecar will fall back to Python tokenisation
    # for this model.
    if not isinstance(raw, str):
        return None
    canonical = raw.encode("utf-8")

    target_dir = _TOKENIZER_STAGING_DIR / _safe_model_id_for_path(model_id)
    target_path = target_dir / "tokenizer.json"
    try:
        if target_path.is_file() and target_path.stat().st_size == len(canonical):
            # Size match is a cheap proxy for byte identity. The sidecar
            # additionally hashes on its side and reconciles against the
            # ``tokenizer_id`` on the descriptor, so a false positive
            # here just means the registry refuses the registration and
            # Python keeps tokenising — never a silent mis-frame.
            return str(target_path)
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = target_dir / f"tokenizer.json.{os.getpid()}.tmp"
        tmp_path.write_bytes(canonical)
        tmp_path.replace(target_path)
        return str(target_path)
    except OSError:
        logger.warning(
            "materialise_tokenizer: failed to write %s — sidecar will fall back to Python tokenisation",
            target_path,
            exc_info=True,
        )
        return None


def _maybe_dense_raw_output(
    formatted: dict[str, Any],
    config: Any,
    output_types: list[str],
) -> RawOutput | None:
    """Return a ``RawOutput`` for the dense-only fast path, or ``None``
    to fall back to the Python-framed fallback path.

    All conditions must hold — the gate is deliberately strict so
    Rust-side framing only intercepts cases the Rust shaper is known
    to produce byte-identical bytes for.
    """
    import numpy as np  # noqa: PLC0415

    if output_types != ["dense"]:
        return None
    if set(formatted.keys()) - {"dense"}:
        # Sparse / multivector in the same item would need different
        # Rust framers — not in v1.
        return None
    arr = formatted.get("dense")
    if not isinstance(arr, np.ndarray):
        return None
    if arr.dtype != np.float32:
        # Binary (uint8 bit-packed), float16, int8 all need different
        # framers and/or dtype tags; Python still handles them.
        return None
    if arr.ndim != 1:
        return None

    encode_task = getattr(getattr(config, "tasks", None), "encode", None)
    dense_cfg = getattr(encode_task, "dense", None) if encode_task else None
    dense_dim = dense_cfg.dim if dense_cfg else None
    dim = int(dense_dim) if dense_dim is not None else int(arr.shape[0])
    if arr.shape[0] != dim:
        # Don't try to hide a shape mismatch; fall back and let the
        # legacy path mis-label it the same way it does today rather
        # than introduce a new error class here.
        return None

    # ``arr.tolist()`` widens each ``np.float32`` to a Python ``float``
    # (f64). The Rust side narrows back to ``f32`` on decode — this
    # round-trip is exact because every f32 has a unique f64
    # representation. The Rust shaper then widens back to f64 before
    # emitting the ``msgpack_numpy`` sentinel's raw-bytes payload,
    # matching Python's ``arr.tobytes()`` bit-for-bit.
    return RawOutput(
        dense=DenseOutput(
            values=arr.tolist(),
            dim=dim,
            # v1 policy: adapter-side normalize stays in Python.
            # Flipping this to ``True`` is a later optimisation.
            normalize=False,
        ),
    )


def _maybe_sparse_raw_output(
    formatted: dict[str, Any],
    config: Any,
    output_types: list[str],
) -> RawOutput | None:
    """Sparse-only fast path. Returns a ``RawOutput`` carrying a
    ``SparseOutput`` when every v1 invariant holds, otherwise ``None``
    so the Python-framed fallback path takes over.

    The Rust shaper emits the exact bytes that
    ``_wrap_encode_output`` packs today — see
    ``sie_server_sidecar::output::build_sparse_payload`` and the
    byte-identity tests in
    ``test_stage1d_byte_identity.py::test_sparse_legacy_matches_rust_golden``.
    """
    import numpy as np  # noqa: PLC0415

    if output_types != ["sparse"]:
        return None
    if set(formatted.keys()) - {"sparse"}:
        return None
    sparse_in = formatted.get("sparse")
    if not isinstance(sparse_in, dict):
        return None
    indices = sparse_in.get("indices")
    values = sparse_in.get("values")
    if indices is None or values is None:
        return None
    if not isinstance(indices, np.ndarray) or not isinstance(values, np.ndarray):
        return None
    if indices.ndim != 1 or values.ndim != 1:
        return None
    if indices.shape[0] != values.shape[0]:
        return None
    # Adapter-layer convention is ``np.int32`` indices; anything
    # wider / signedness-different would reshape on .tolist() but we
    # stay strict so the gate is obvious at review time.
    if indices.dtype != np.int32:
        return None
    # v1: float32 values only. float16 (the other dtype the legacy
    # path labels) stays on Python until we teach the Rust shaper
    # the ``"<f2"`` sentinel variant.
    if values.dtype != np.float32:
        return None

    encode_task = getattr(getattr(config, "tasks", None), "encode", None)
    sparse_cfg = getattr(encode_task, "sparse", None) if encode_task else None
    sparse_dim = sparse_cfg.dim if sparse_cfg else None
    dims = int(sparse_dim) if sparse_dim is not None else None

    return RawOutput(
        sparse=SparseOutput(
            # ``.tolist()`` widens np.int32 → Python int (exact) and
            # np.float32 → Python float (exact round-trip). Rust
            # rehydrates via ``Vec<i32>`` / ``Vec<f32>`` with narrowing.
            indices=indices.tolist(),
            values=values.tolist(),
            dims=dims,
        ),
    )


def _maybe_multivector_raw_output(
    formatted: dict[str, Any],
    config: Any,
    output_types: list[str],
    *,
    f16_bytes: bool = False,
) -> RawOutput | None:
    """Multivector-only fast path for the Rust output shaper.

    With ``f16_bytes`` (the sidecar declares it takes float16 byte buffers) a
    float16 matrix travels as its little-endian bytes in ``values_f16``: 2 bytes
    a value, where a list of Python floats packs as 9-byte msgpack doubles.
    Wide multivector models need it to stay under the IPC response cap: one
    8,192-token document of a 2,048-dim model is 16.8M values, 144 MiB as
    doubles against 32 MiB as float16.

    Mirrors the invariants of the ``multivector`` branch of
    ``_wrap_encode_output``:

      * Single output key == ``multivector``.
      * ``np.float32`` or ``np.float16`` 2-D ``[num_tokens, token_dims]`` ndarray.
      * NOT bit-packed binary (``shape[1] < mv_dim`` with uint8
        dtype) — the binary path stays in Python for v1 because the
        Rust shaper does not know the ``"binary"`` dtype tag yet.
      * ``shape[1]`` matches the configured ``token_dims`` when the
        model exposes one, so the Rust shaper's ``num_tokens ×
        token_dims`` invariant holds without Python-side backfill.
    """
    import numpy as np  # noqa: PLC0415

    _MV_NDIM = 2  # `[num_tokens, token_dims]` — the only shape we forward.

    if output_types != ["multivector"]:
        return None
    if set(formatted.keys()) - {"multivector"}:
        return None
    arr = formatted.get("multivector")
    if not isinstance(arr, np.ndarray):
        return None
    if arr.dtype not in (np.float32, np.float16):
        return None
    if arr.ndim != _MV_NDIM:
        return None

    encode_task = getattr(getattr(config, "tasks", None), "encode", None)
    mv_cfg = getattr(encode_task, "multivector", None) if encode_task else None
    mv_dim = mv_cfg.dim if mv_cfg else None

    num_tokens = int(arr.shape[0])
    if mv_dim is not None:
        # Bit-packed binary has shape[1] == dim/8 with uint8 dtype —
        # the dtype check above already refused uint8, but also
        # refuse a narrower float32 shape just in case an adapter
        # ever pre-flattens/truncates.
        if arr.shape[1] != int(mv_dim):
            return None
        token_dims = int(mv_dim)
    else:
        token_dims = int(arr.shape[1])

    if f16_bytes and arr.dtype == np.float16:
        return RawOutput(
            multivector=MultivectorOutput(
                values=[],
                num_tokens=num_tokens,
                token_dims=token_dims,
                dtype="float16",
                values_f16=np.ascontiguousarray(arr, dtype="<f2").tobytes(),
            ),
        )

    # Values must be contiguous in C order so ``.tobytes()`` (and the
    # Rust ``values.to_le_bytes()`` equivalent) agree. ``tolist()``
    # on a 2-D ndarray returns a nested list; ``ravel()`` flattens
    # row-major first so we stay byte-compatible regardless of input
    # memory layout.
    return RawOutput(
        multivector=MultivectorOutput(
            values=arr.ravel(order="C").tolist(),
            num_tokens=num_tokens,
            token_dims=token_dims,
            dtype=str(arr.dtype),
        ),
    )


# ---------------------------------------------------------------------------
# Wire formatting helpers
# ---------------------------------------------------------------------------

# NOTE: uint8 maps to "uint8", NOT "binary". Bit-packed binary is detected by
# the explicit ``is_binary`` shape-check (``arr.shape < dim``) at each call site,
# which is the SOLE emitter of "binary"; a linear uint8 quantization keeps full
# dimensionality so it must stay labelled "uint8" to match the HTTP path
# (api/encode.py::_format_dense -> np_to_dtype). Mapping uint8->"binary" here
# made the queue path disagree with HTTP for the same request. See #1603.
_NP_DTYPE_MAP = {"float32": "float32", "float16": "float16", "int8": "int8", "uint8": "uint8"}


def _wrap_encode_output(output: dict, config: Any) -> dict:
    """Wrap raw numpy arrays from EncodeHandler.format_output into the
    DenseVector / SparseVector / MultiVector wire format the SDK expects.

    The HTTP path does this via pydantic models (see
    ``api/encode.py::_format_dense`` / ``_format_sparse`` /
    ``_format_multivector``); the queue path publishes msgpack bytes
    directly, so the same wrapping must happen here. Keeping the two
    paths in sync matters — an SDK client that round-trips via HTTP then
    via queue otherwise sees different shapes for ``sparse`` and
    ``multivector``.
    """
    import numpy as np  # noqa: PLC0415

    wrapped = dict(output)

    encode_task = getattr(config, "tasks", None)
    encode_task = getattr(encode_task, "encode", None)

    if "dense" in wrapped and isinstance(wrapped["dense"], np.ndarray):
        arr = wrapped["dense"]
        dense_cfg = getattr(encode_task, "dense", None) if encode_task else None
        dense_dim = dense_cfg.dim if dense_cfg else None

        is_binary = arr.dtype == np.uint8 and dense_dim and arr.shape[0] < dense_dim
        dims = dense_dim if dense_dim is not None else arr.shape[0]
        dtype = "binary" if is_binary else _NP_DTYPE_MAP.get(str(arr.dtype), "float32")

        wrapped["dense"] = {"dims": int(dims), "dtype": dtype, "values": arr}

    if "sparse" in wrapped and isinstance(wrapped["sparse"], dict):
        # Adapter output shape: {"indices": np.ndarray, "values": np.ndarray}
        # SDK wire shape: {"dims": int|None, "dtype": "float32"|"float16",
        #                   "indices": np.ndarray, "values": np.ndarray}
        sparse_in = wrapped["sparse"]
        indices = sparse_in.get("indices")
        values = sparse_in.get("values")
        if indices is not None and values is not None:
            if not isinstance(indices, np.ndarray):
                indices = np.asarray(indices)
            if not isinstance(values, np.ndarray):
                values = np.asarray(values)
            sparse_cfg = getattr(encode_task, "sparse", None) if encode_task else None
            sparse_dim = sparse_cfg.dim if sparse_cfg else None
            dtype = _NP_DTYPE_MAP.get(str(values.dtype), "float32")
            # Sparse only supports float{32,16}; fall back rather than
            # silently mislabel.
            if dtype not in {"float32", "float16"}:
                dtype = "float32"
            wrapped["sparse"] = {
                "dims": int(sparse_dim) if sparse_dim is not None else None,
                "dtype": dtype,
                "indices": indices,
                "values": values,
            }

    if "multivector" in wrapped and isinstance(wrapped["multivector"], np.ndarray):
        arr = wrapped["multivector"]
        mv_cfg = getattr(encode_task, "multivector", None) if encode_task else None
        mv_dim = mv_cfg.dim if mv_cfg else None
        # Binary multivector packs `dim/8` bytes per token; detect by
        # `shape[1] < mv_dim` like `_format_multivector` does.
        if arr.dtype == np.uint8 and mv_dim is not None and arr.shape[1] < mv_dim:
            token_dims = int(mv_dim)
            dtype = "binary"
        else:
            token_dims = int(mv_dim if mv_dim is not None else arr.shape[1])
            dtype = _NP_DTYPE_MAP.get(str(arr.dtype), "float32")
        wrapped["multivector"] = {
            "token_dims": token_dims,
            "num_tokens": int(arr.shape[0]),
            "dtype": dtype,
            "values": arr,
        }

    return wrapped


def _rejected_config_mapping(model_config: str, model_id: str) -> dict[str, Any] | None:
    """Return a rejected model config as a mapping for hashing, if it names ``model_id``."""
    try:
        raw = yaml.safe_load(model_config) if model_config.strip() else None
    except yaml.YAMLError:
        return None
    if not isinstance(raw, dict) or raw.get("sie_id", model_id) != model_id:
        return None
    return raw


def _rejected_entry_mapping(entry: ReplaceModelConfigEntry, model_id: str) -> dict[str, Any] | None:
    """Return a rejected export entry as a mapping for hashing, if it names ``model_id``."""
    return _rejected_config_mapping(entry.model_config, model_id)


def _parse_exported_model_config(entry: ReplaceModelConfigEntry) -> ModelConfig:
    if not entry.model_config.strip():
        msg = "model_config is required"
        raise ValueError(msg)

    raw = yaml.safe_load(entry.model_config)
    if not isinstance(raw, dict):
        msg = "model_config must decode to a YAML mapping"
        raise ValueError(msg)

    model_config = ModelConfig(**raw)
    if entry.model_id and model_config.sie_id != entry.model_id:
        msg = f"model_id mismatch: export={entry.model_id!r} config={model_config.sie_id!r}"
        raise ValueError(msg)
    return model_config


# ---------------------------------------------------------------------------
# QueueExecutor
# ---------------------------------------------------------------------------


@dataclass
class _IsolationBudget:
    """Re-run passes one encode batch may still spend isolating bad input.

    Shared across the batch's sub-groups so a systemic failure cannot pay the
    bisection cost afresh in each one. See
    :data:`_MAX_ENCODE_ISOLATION_PASSES`.
    """

    remaining: int

    def spend(self) -> bool:
        """Consume one split, or report that the budget is gone."""
        if self.remaining <= 0:
            return False
        self.remaining -= 1
        return True


class QueueExecutor:
    """NATS-free execution layer fronted by the IPC server for the worker-sidecar.

    The executor owns the path from "decoded work items have arrived for model X"
    to "per-item outcomes ready to be ACKed, NAKed, or replied to". It does NOT
    own JetStream fetch, ACK/NAK, payload store fetch, or reply publish — those
    live in the worker-sidecar.
    """

    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry
        # Per-model descriptor cache. Populated on the first
        # ``EnsureModelReady`` for a model and reused on every
        # subsequent batch's handshake (the dispatcher re-handshakes
        # per group). Keeps file I/O off the hot path:
        # ``_materialise_tokenizer`` runs once at cold start, then we
        # just hand back the cached struct. Cleared by
        # :meth:`invalidate_model_descriptor` when a model is unloaded
        # or hot-reloaded.
        self._descriptor_cache: dict[str, ModelDescriptor] = {}
        # Per bundle: the control-plane adapter list the latest config arrived
        # with, and the raw entries of the latest export this worker's schema
        # rejected. Both feed ``bundle_config_view``.
        self._control_plane_adapters: dict[str, frozenset[str]] = {}
        self._rejected_configs: dict[str, dict[str, dict[str, Any]]] = {}
        self._view_state_version = 0
        self._view_cache: dict[str, tuple[tuple[int, int], BundleConfigView]] = {}

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    def loaded_model_names(self) -> list[str]:
        """Return sorted currently loaded model ids for sidecar health heartbeats."""
        return sorted(self._registry.loaded_model_names)

    def loading_model_names(self) -> list[str]:
        """Return sorted model ids currently in ``_loading`` for health heartbeats."""
        return sorted(self._registry.loading_model_names)

    def invalidate_model_descriptor(self, model_id: str) -> None:
        """Drop the cached descriptor for ``model_id``.

        Called when a model is unloaded or hot-reloaded so the next
        ``EnsureModelReady`` re-materialises the tokeniser and the
        sidecar picks up the new ``tokenizer_id``. Safe to call for
        unknown models (no-op).
        """
        self._descriptor_cache.pop(model_id, None)

    def bundle_config_view(self, bundle_id: str) -> BundleConfigView:
        """Return the advertised hash and unsupported model ids for ``bundle_id``."""
        key = (int(getattr(self._registry, "_config_version", 0)), self._view_state_version)
        cached = self._view_cache.get(bundle_id)
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            view = compute_bundle_config_view(
                self._registry,
                bundle_id,
                control_plane_adapters=self._control_plane_adapters.get(bundle_id),
                rejected_configs=self._rejected_configs.get(bundle_id),
            )
        except BundleMetadataUnavailableError:
            logger.exception(
                "Unable to load bundle metadata for %s; returning empty bundle_config_hash to avoid widened hash scope",
                bundle_id,
            )
            return BundleConfigView("", [])
        self._view_cache[bundle_id] = (key, view)
        return view

    def _record_control_plane_adapters(self, bundle_id: str, adapters: list[str] | None) -> None:
        if adapters is None:
            return
        scope = frozenset(adapter for adapter in adapters if adapter)
        if self._control_plane_adapters.get(bundle_id) != scope:
            self._control_plane_adapters[bundle_id] = scope
            self._view_state_version += 1

    def accepts_execution_config(self, bundle_id: str, model_id: str, expected_hashes: set[str]) -> bool:
        """Check pinned execution against live authority; caller retains a registry lease."""
        if not bundle_id or not expected_hashes:
            return False
        view = self.bundle_config_view(bundle_id)
        return bool(
            view.bundle_config_hash
            and expected_hashes == {view.bundle_config_hash}
            and model_id not in view.unsupported_models
            and bundle_model_is_supported(
                self._registry,
                bundle_id,
                model_id,
                control_plane_adapters=self._control_plane_adapters.get(bundle_id),
            )
        )

    async def apply_model_config(self, req: ApplyModelConfigRequest) -> ApplyModelConfigResponse:
        """Validate and add a bundle-scoped config delta to the local registry.

        A delta whose config this worker rejects is handled like a rejected
        export entry in :meth:`replace_model_configs`: the model keeps its
        current registry entries, if any, and the received config is hashed and
        reported in ``unsupported_models``. A config that cannot be attributed
        to the notification's model still fails the apply.
        """
        if not req.bundle_id:
            msg = "bundle_id is required"
            raise ValueError(msg)
        if not req.model_config.strip():
            msg = "model_config is required"
            raise ValueError(msg)
        self._record_control_plane_adapters(req.bundle_id, req.bundle_adapters)

        try:
            raw = yaml.safe_load(req.model_config)
            if not isinstance(raw, dict):
                msg = "model_config must decode to a YAML mapping"
                raise ValueError(msg)

            model_config = ModelConfig(**raw)
            if req.model_id and model_config.sie_id != req.model_id:
                msg = f"model_id mismatch: notification={req.model_id!r} config={model_config.sie_id!r}"
                raise ValueError(msg)

            updated_model_ids = await self._registry.add_config_async(model_config)
        except (TypeError, ValueError, yaml.YAMLError) as exc:
            rejected = _rejected_config_mapping(req.model_config, req.model_id) if req.model_id else None
            if rejected is None:
                raise
            logger.warning(
                "Rejected model config delta %r for bundle %s; keeping its current config, if any: %s",
                req.model_id,
                req.bundle_id,
                exc,
            )
            self._rejected_configs.setdefault(req.bundle_id, {})[req.model_id] = rejected
            self._view_state_version += 1
        else:
            for model_id in updated_model_ids:
                self.invalidate_model_descriptor(model_id)
            if self._rejected_configs.get(req.bundle_id, {}).pop(model_config.sie_id, None) is not None:
                self._view_state_version += 1
        view = self.bundle_config_view(req.bundle_id)
        return ApplyModelConfigResponse(
            applied=True,
            bundle_config_hash=view.bundle_config_hash,
            config_version=int(getattr(self._registry, "_config_version", 0)),
            unsupported_models=view.unsupported_models,
        )

    def compute_bundle_config_hash(self, bundle_id: str) -> str:
        """Return the registry hash for ``bundle_id``, scoped by this image's bundle file.

        ``Ping`` reports this hash without ``unsupported_models``, and a sidecar
        with no committed state advertises it. A hash that travels without that
        list must imply that this image serves every model it covers, so it is
        never scoped by the control-plane adapter list.
        """
        if not bundle_id:
            return ""
        return compute_bundle_config_hash_cached(self._registry, bundle_id)

    async def replace_model_configs(self, req: ReplaceModelConfigsRequest) -> ReplaceModelConfigsResponse:
        """Replace the bundle-scoped registry view from a full export snapshot.

        An entry with an invalid schema or per-model options is logged, and
        that model keeps its current registry entries, if any. An invalid entry
        without an identifiable model, duplicate valid model IDs, and cross-model
        pool conflicts reject the whole snapshot before any registry mutation.
        The returned hash covers the received entries, scoped by the
        control-plane adapter list when the request carries one; a rejected
        model whose retained config differs in hashed fields is reported in
        ``unsupported_models``. The sidecar advertises the hash only when it
        equals the control-plane hash.
        """
        if not req.bundle_id:
            msg = "bundle_id is required"
            raise ValueError(msg)
        self._record_control_plane_adapters(req.bundle_id, req.bundle_adapters)

        configs: list[ModelConfig] = []
        rejected: set[str] = set()
        rejected_configs: dict[str, dict[str, Any]] = {}
        for entry in req.models:
            model_id = entry.model_id
            try:
                model_config = _parse_exported_model_config(entry)
                model_id = model_config.sie_id
                for expanded in expand_profile_variants([model_config]).values():
                    validate_no_legacy_scalar_lora_id(name=expanded.sie_id, config=expanded)
                    validate_profile_upstreams(expanded)
                    await asyncio.to_thread(
                        validate_model_routing,
                        expanded,
                        device=self._registry.profile_execution_device(expanded.sie_id),
                        engine_config=self._registry.engine_config,
                    )
                configs.append(model_config)
            except (TypeError, ValueError, yaml.YAMLError) as exc:
                if not model_id:
                    msg = "cannot identify rejected model config; authoritative snapshot was not applied"
                    raise ValueError(msg) from exc
                logger.warning(
                    "Rejected exported model config %r for bundle %s; keeping its current config, if any: %s",
                    model_id,
                    req.bundle_id,
                    exc,
                )
                rejected.add(model_id)
                if (raw := _rejected_entry_mapping(entry, model_id)) is not None:
                    rejected_configs[model_id] = raw

        invalidated = await self._registry.replace_configs_async(configs, retained_models=rejected)
        for model_id in invalidated:
            self.invalidate_model_descriptor(model_id)
        accepted_ids = {config.sie_id for config in configs}
        self._rejected_configs[req.bundle_id] = {
            model_id: raw for model_id, raw in rejected_configs.items() if model_id not in accepted_ids
        }
        self._view_state_version += 1
        view = self.bundle_config_view(req.bundle_id)
        applied_configs = self._registry.get_configs_snapshot(req.bundle_id)
        applied_models = sorted(applied_configs)
        applied_profiles = sorted(
            {
                variant_source[1] if (variant_source := config.synthetic_profile_variant_source) else "default"
                for config in applied_configs.values()
            }
        )
        return ReplaceModelConfigsResponse(
            applied=True,
            bundle_config_hash=view.bundle_config_hash,
            config_version=int(getattr(self._registry, "_config_version", 0)),
            applied_models=applied_models,
            applied_profiles=applied_profiles,
            unsupported_models=view.unsupported_models,
        )

    async def set_pinned_models(self, req: SetPinnedModelsRequest) -> SetPinnedModelsResponse:
        """Apply the gateway's authoritative pinned-model set to the local registry."""
        pinned = await self._registry.set_pinned_models(req.models)
        return SetPinnedModelsResponse(applied=True, pinned_count=len(pinned))

    # -- Readiness ---------------------------------------------------------

    async def ensure_model_ready(self, model_id: str) -> ReadinessState:
        """Return the current readiness state for a model, triggering a load if needed.

        Mapping (for the Rust side):
        - ``ready``: continue processing
        - ``loading_started``: progress-ACK and recheck (this call triggered a new load)
        - ``loading_in_progress``: progress-ACK and recheck with a longer delay
        - ``retry_later``: NAK with base delay (unknown model, or a transient
          load failure whose cooldown is still running)
        - ``failed``: TERMINAL — dead-letter as ``MODEL_LOAD_FAILED`` (do NOT
          recheck). Emitted when the registry holds a PERMANENT
          ``LoadFailure`` (``cooldown=permanent``).

        #1786 fast-path twin: a permanent load failure (e.g. gated repo,
        missing dependency) otherwise collapses into ``loading_in_progress``
        here — ``start_load_async`` returns ``False`` under the
        ``registry.is_failed`` guard, indistinguishable from "still loading".
        The Rust sidecar then re-drives ``EnsureModelReady`` every ~10s
        forever and the client hangs. We consult the registry's failure
        record DIRECTLY and report the terminal ``failed`` state for the
        *permanent* classes only, using the SAME ``get_failure().is_permanent``
        classification as the direct-HTTP ``check_not_failed`` gate and the
        Modal lane's ``worker_runtime._terminal_load_failure``. Transient
        failures are not terminal: while their cooldown runs they report
        ``retry_later``, so the sidecar NAKs the item with a delay and it is
        redelivered, possibly to a worker that has the model loaded, instead
        of being held on this worker for the whole cooldown.
        """
        if not self._registry.has_model(model_id):
            return "retry_later"

        if self._registry.is_loaded(model_id):
            return "ready"

        failure = self._registry.get_failure(model_id)
        if failure is not None and failure.is_permanent:
            return "failed"

        if self._registry.is_loading(model_id):
            return "loading_in_progress"

        if failure is not None and failure.in_cooldown(time.monotonic()):
            return "retry_later"

        try:
            started = await self._registry.start_load_async(model_id, self._registry.device)
        except KeyError:
            # Unknown model — gateway should not be sending us work for it, but
            # be defensive: tell caller to retry rather than hard-erroring.
            return "retry_later"
        except Exception:  # noqa: BLE001
            logger.warning("ensure_model_ready: start_load_async failed for %s", model_id, exc_info=True)
            return "retry_later"

        if started:
            return "loading_started"
        # ``start_load_async`` refused to start a new attempt. Usually a
        # transient failure still in cooldown or a concurrent load already
        # in flight — both retryable. But it could also be a PERMANENT
        # failure recorded in the narrow window since the up-front check, so
        # re-read the record and dead-letter rather than re-drive forever.
        failure = self._registry.get_failure(model_id)
        if failure is not None and failure.is_permanent:
            return "failed"
        if failure is not None and failure.in_cooldown(time.monotonic()):
            return "retry_later"
        return "loading_in_progress"

    # -- Handshake-driven model descriptor --------------------------------

    def get_model_descriptor(self, model_id: str) -> ModelDescriptor | None:
        """Return the ``ModelDescriptor`` carried on the
        ``EnsureModelReadyResponse`` for this model, or ``None`` if the
        adapter has nothing structured to declare yet (slow tokenizer,
        image / audio adapter, model not yet loaded).

        The descriptor lets the worker-sidecar discover per-model
        capabilities at runtime; see
        ``packages/sie_server_sidecar/docs/architecture-guide.md``.

        Populates:

        * ``tokenizer_path`` — path to a sidecar-readable
          ``tokenizer.json`` materialised from
          ``preprocessor.backend_tokenizer.to_str(pretty=False)``. Stays
          ``None`` for slow tokenizers (no canonical JSON to ship) and
          for adapters that don't expose a ``TextPreprocessor`` (image /
          audio).
        * ``tokenizer_id`` — BLAKE3 (32 hex) of the canonical tokenizer
          JSON. Same value the sidecar will compute from the
          materialised file, so the two sides can verify byte-identity
          before enabling the Rust-tokenise fast path.
        * ``max_seq_len`` — ``tokenizer.model_max_length`` when sane
          (``< 10**6``; HF's ``VERY_LARGE_INTEGER`` sentinel reads as
          ``None`` here).
        * ``output_types`` — informational; left empty for now since
          per-request shape checks in ``_maybe_*_raw_output`` are the
          authoritative gate. Future work can populate from
          ``adapter.supported_output_types`` if/when adapters expose it.
        * ``supports_run_batch`` — every Python adapter does.
        * ``max_concurrent_dispatch`` — the worker's dispatch width (see
          ``ModelWorker.dispatch_width``).
        * ``max_loras_per_batch`` — distinct LoRAs one batch may mix when the
          adapter selects LoRA per request (see
          ``ModelWorker.max_loras_per_batch``).

        Cached after the first successful build; the dispatcher
        re-handshakes on every batch and we don't want to re-stat the
        staging dir each time. Use
        :meth:`invalidate_model_descriptor` on unload / hot reload.
        """
        cached = self._descriptor_cache.get(model_id)
        if cached is not None:
            return cached

        # Gate on the model actually being loaded — calling this before
        # ``ensure_model_ready`` would race the registry. The IPC
        # server only invokes us on the ``ready`` branch so this is
        # belt-and-braces, but it also short-circuits MagicMock-based
        # tests where ``get_worker`` returns ``None`` for unknown ids.
        try:
            if self._registry.get_worker(model_id) is None:
                return None
        except (KeyError, AttributeError):
            return None

        tokenizer_path: str | None = None
        tokenizer_id: str | None = None
        max_seq_len: int | None = None

        try:
            preprocessor = self._registry.preprocessor_registry.get_preprocessor(model_id, "text")
        except Exception:  # noqa: BLE001
            preprocessor = None
        if preprocessor is not None and hasattr(preprocessor, "tokenizer_id"):
            try:
                candidate_id = preprocessor.tokenizer_id  # may be None for slow tokenizers
            except Exception:  # noqa: BLE001
                logger.debug("get_model_descriptor: tokenizer_id property raised for %s", model_id, exc_info=True)
                candidate_id = None
            # Strict type guard: only ``str`` survives. Test fixtures
            # often pass ``MagicMock``-based preprocessors whose
            # ``tokenizer_id`` would otherwise be a Mock; treating that
            # as a real id would crash msgpack later.
            if isinstance(candidate_id, str):
                tokenizer_id = candidate_id
            inner = getattr(preprocessor, "_tokenizer", None)
            if inner is not None:
                tokenizer_path = _materialise_tokenizer(model_id, inner)
                # ``model_max_length`` is set to a giant sentinel
                # (``int(1e30)``) when the tokenizer doesn't declare a
                # cap; treat anything implausibly large as "unset".
                raw_max = getattr(inner, "model_max_length", None)
                if (
                    isinstance(raw_max, int)
                    and not isinstance(raw_max, bool)
                    and 0 < raw_max < _TOKENIZER_MAX_SEQ_LEN_PLAUSIBILITY_CAP
                ):
                    max_seq_len = raw_max

        # Surface the adapter's model-default templates so the sidecar
        # can apply them before tokenising in Rust. All
        # text adapters store these as ``_query_template`` /
        # ``_doc_template`` (set in their ``__init__`` from the model
        # YAML). Image / audio adapters and adapters without text
        # templating leave them as ``None``, which keeps the sidecar
        # on the legacy "no Rust-side templating" path for that model.
        # ``MagicMock``-based test fixtures and adapters that don't
        # follow the convention silently degrade the same way.
        default_query_template: str | None = None
        default_doc_template: str | None = None
        max_concurrent_dispatch: int | None = None
        max_loras_per_batch: int | None = None
        extract_items_share_batches: bool | None = None
        try:
            worker = self._registry.get_worker(model_id)
            adapter = worker.adapter if worker is not None else None
        except Exception:  # noqa: BLE001
            worker = None
            adapter = None
        # The worker's own dispatch width: above 1 only for an adapter that
        # declares ``max_concurrent_dispatch() > 1`` and has no LoRA state.
        width = getattr(worker, "dispatch_width", None)
        if isinstance(width, int) and not isinstance(width, bool) and width > 0:
            max_concurrent_dispatch = width
        lora_limit = getattr(worker, "max_loras_per_batch", None)
        if isinstance(lora_limit, int) and not isinstance(lora_limit, bool) and lora_limit > 0:
            max_loras_per_batch = lora_limit
        if adapter is not None:
            shares = getattr(adapter, "extract_items_share_batches", None)
            try:
                extract_items_share_batches = True if callable(shares) and shares() is True else None
            except Exception:  # noqa: BLE001 - a dispatch hint must never fail readiness
                extract_items_share_batches = None
            qt = getattr(adapter, "_query_template", None)
            if isinstance(qt, str):
                default_query_template = qt
            dt = getattr(adapter, "_doc_template", None)
            if isinstance(dt, str):
                default_doc_template = dt

        descriptor = ModelDescriptor(
            tokenizer_path=tokenizer_path,
            tokenizer_id=tokenizer_id,
            max_seq_len=max_seq_len,
            output_types=[],
            supports_run_batch=True,
            default_query_template=default_query_template,
            default_doc_template=default_doc_template,
            max_concurrent_dispatch=max_concurrent_dispatch,
            max_loras_per_batch=max_loras_per_batch,
            extract_items_share_batches=extract_items_share_batches,
        )
        self._descriptor_cache[model_id] = descriptor
        return descriptor

    def get_batch_budget(self, model_id: str) -> int | None:
        """Return the per-batch dispatch budget for a model, or ``None`` if
        unknown / model not loaded.

        Reads ``worker._batch_config.max_batch_requests`` when available. Queue
        consumers (Python or Rust) use this to cap how many messages for
        one model are processed per fetch batch so a hot model doesn't
        monopolise the GPU.
        """
        try:
            worker = self._registry.get_worker(model_id)
        except (KeyError, AttributeError):
            return None
        if worker is None:
            return None
        batch_config = getattr(worker, "_batch_config", None)
        if batch_config is None:
            return None
        budget = getattr(batch_config, "max_batch_requests", None)
        if isinstance(budget, int) and budget > 0:
            return budget
        return None

    def get_max_batch_tokens(self, model_id: str) -> int | None:
        """Return the model's batch cost budget, or ``None`` if unknown / not loaded.

        Reads the worker's static ``config.max_batch_tokens`` (the resolved
        profile value), not ``_batch_config.max_batch_cost``, which the
        direct-path adaptive controller rewrites as it steps. The
        worker-sidecar derives the model's batch cost cap and adaptive cost
        range from it.
        """
        try:
            worker = self._registry.get_worker(model_id)
        except (KeyError, AttributeError):
            return None
        if worker is None:
            return None
        budget = getattr(getattr(worker, "config", None), "max_batch_tokens", None)
        if isinstance(budget, int) and not isinstance(budget, bool) and budget > 0:
            return budget
        return None

    def get_adaptive_batching(self, model_id: str) -> AdaptiveBatchingOverrides | None:
        """Return the model's profile adaptive-batching overrides (#1135).

        Reads the merged profile the worker was loaded with
        (``WorkerConfig.adaptive_batching_profile``): only fields the
        operator actually set are carried, so a model without profile
        overrides reports ``None`` and the worker-sidecar keeps its
        env/default controller for it. ``None`` also when the model is
        unknown / not loaded.
        """
        try:
            worker = self._registry.get_worker(model_id)
        except (KeyError, AttributeError):
            return None
        if worker is None:
            return None
        profile = getattr(getattr(worker, "config", None), "adaptive_batching_profile", None)
        if not isinstance(profile, ProfileAdaptiveBatching):
            return None
        overrides = AdaptiveBatchingOverrides(
            enabled=profile.enabled,
            target_p50_ms=profile.target_p50_ms,
            calibration_multiplier=profile.calibration_multiplier,
            min_target_p50_ms=profile.min_target_p50_ms,
            max_target_p50_ms=profile.max_target_p50_ms,
            min_wait_ms=profile.min_wait_ms,
            max_wait_ms=profile.max_wait_ms,
            gain=profile.gain,
            integral_gain=profile.integral_gain,
        )
        if all(value is None for value in msgspec.structs.astuple(overrides)):
            return None
        return overrides

    @staticmethod
    def _options_key(options: dict[str, Any] | None) -> bytes:
        return pack_msgpack(options, use_bin_type=True) if options else b""

    @staticmethod
    def _batch_profile(items: list[Any]) -> str:
        profiles = {str(item.profile_id or "default") for item in items}
        return profiles.pop() if len(profiles) == 1 else "other"

    @classmethod
    def _score_sub_group_sizes(cls, items: list[ScoreBatchItem]) -> list[int]:
        groups: dict[tuple[Any, ...], int] = {}
        for bi in items:
            key = (bi.instruction, cls._options_key(bi.options))
            groups[key] = groups.get(key, 0) + 1
        return list(groups.values())

    @staticmethod
    def _extract_lora(options: dict[str, Any] | None) -> str | None:
        if not options:
            return None
        raw = options.get("lora")
        if isinstance(raw, str) and raw:
            return raw
        return None

    @classmethod
    def _extract_sub_group_sizes(cls, items: list[ExtractBatchItem]) -> list[int]:
        groups: dict[tuple[Any, ...], int] = {}
        for bi in items:
            key = (
                cls._extract_lora(bi.options),
                tuple(bi.labels) if bi.labels else None,
                bi.instruction,
                cls._options_key(bi.options),
            )
            groups[key] = groups.get(key, 0) + 1
        return list(groups.values())

    # -- Encode ------------------------------------------------------------

    async def process_encode_batch(self, req: ProcessEncodeBatchRequest) -> BatchOutcome:
        """Run an encode batch through EncodePipeline and return per-item outcomes.

        Sub-grouping: items from different API requests may have different ``output_types``,
        ``instruction``, ``is_query``, or ``options`` — these cannot share a
        single ``EncodePipeline.run_encode()`` call.
        """
        model_id = req.model_id
        items = req.items

        try:
            config = self._registry.get_config(model_id)
        except KeyError:
            # Model evicted mid-batch — NAK all items so another worker (or
            # this one after re-loading) processes them.
            return BatchOutcome(outcomes=[_nak_outcome(it) for it in items])

        outcomes: dict[str, ItemOutcome] = {}

        # Group key includes `profile_id` and `bundle_config_hash` — the
        # gateway uses those to select adapter variants / postprocessors,
        # and merging items with different values would run the wrong
        # pipeline. Keep the key in sync with whatever `EncodePipeline.run_encode`
        # actually reads; add more fields here if it grows.
        groups: dict[tuple, list[EncodeBatchItem]] = {}
        for bi in items:
            # Preserve an explicit empty list so the shared output validator
            # rejects it just like the HTTP ingress. Only an absent value
            # receives the public dense default.
            output_types = tuple(bi.output_types) if bi.output_types is not None else ("dense",)
            options_key = pack_msgpack(bi.options, use_bin_type=True) if bi.options else b""
            key = (
                output_types,
                bi.instruction,
                bi.is_query,
                options_key,
                bi.profile_id,
                bi.bundle_config_hash,
            )
            groups.setdefault(key, []).append(bi)

        if worker_telemetry_enabled():
            worker_telemetry().runtime_batch_dispatched(
                operation="encode",
                model=model_id,
                profile=self._batch_profile(items),
                total_items=len(items),
                subgroup_sizes=(len(group) for group in groups.values()),
            )

        # One isolation budget for the whole batch: a systemic decoder failure
        # would otherwise pay the bisection cost again in every sub-group.
        isolation = _IsolationBudget(remaining=_MAX_ENCODE_ISOLATION_PASSES)
        runs = [
            functools.partial(
                self._run_encode_group,
                model_id=model_id,
                config=config,
                group=group,
                output_types=list(group_key[0]),
                instruction=group_key[1],
                is_query=group_key[2],
                # The group's own options, not a msgpack round-trip of the
                # grouping key: every item in the group packed to the same
                # bytes by construction, and re-decoding would turn any tuple
                # into a list on the way back.
                request_options=group[0].options or {},
                outcomes=outcomes,
                isolation=isolation,
                f16_bytes=req.accepts_batched_f16_multivectors,
            )
            for group_key, group in groups.items()
        ]
        await _run_groups(runs, concurrently=self._worker_dispatch_width(model_id) > 1)

        return BatchOutcome(outcomes=[outcomes[bi.work_item_id] for bi in items])

    def _worker_dispatch_width(self, model_id: str) -> int:
        """Batches the model's worker runs at once (``ModelWorker.dispatch_width``), 1 when unknown."""
        try:
            width = getattr(self._registry.get_worker(model_id), "dispatch_width", 1)
        except (KeyError, AttributeError):
            return 1
        return width if isinstance(width, int) and not isinstance(width, bool) and width > 0 else 1

    async def _run_encode_group(
        self,
        *,
        model_id: str,
        config: Any,
        group: list[EncodeBatchItem],
        output_types: list[str],
        instruction: str | None,
        is_query: bool,
        request_options: dict[str, Any],
        outcomes: dict[str, ItemOutcome],
        isolation: _IsolationBudget,
        depth: int = 0,
        f16_bytes: bool = False,
    ) -> None:
        """Run one encode sub-group and record its per-item outcomes.

        Split out of :meth:`process_encode_batch` so an adapter-level
        ``InvalidInputError`` can be isolated by re-running narrower groups —
        see :meth:`_isolate_encode_invalid_input`. ``isolation`` is the batch's
        shared re-run budget and ``depth`` the current bisection depth, both
        carried only for that path. ``f16_bytes``: the sidecar takes float16
        multivectors as byte buffers (see :func:`_maybe_multivector_raw_output`).
        """
        # Validate each item against the typed Item contract at the seam
        # (parity with the HTTP path). A per-item decode failure is isolated
        # as an INVALID_INPUT outcome so one malformed item cannot fail its
        # whole sub-group. See decode_item / issue #1537.
        good_group: list[EncodeBatchItem] = []
        server_items: list[Item] = []
        for bi in group:
            try:
                server_items.append(decode_item(bi.item, f"items[{bi.item_index}]"))
            except (msgspec.ValidationError, InvalidMediaError) as decode_exc:
                outcomes[bi.work_item_id] = _inference_exception_outcome(bi, decode_exc)
                continue
            good_group.append(bi)
        if not good_group:
            return
        # Collect worker-sidecar prepared_tokens aligned with
        # ``server_items``. ``None`` per item is expected for the
        # v1 safety-rule skips (`is_query`, `instruction`,
        # non-text, empty text). The pipeline accepts the mix
        # per-item: items with usable Rust bytes skip Python
        # tokenisation, items with ``None`` are tokenised in
        # Python and spliced back — see
        # ``TextPreprocessor.try_prepare_from_prepared_tokens``
        # for the hybrid policy. Whole-batch fallback only fires
        # on correctness-critical drift (tokenizer_id mismatch,
        # malformed wire shape).
        prepared_tokens_per_item = [bi.prepared_tokens for bi in good_group]
        if not any(pt is not None for pt in prepared_tokens_per_item):
            # Not a single fast-path candidate — pass None so the
            # pipeline doesn't even bother looking up the
            # preprocessor's cached tokenizer_id.
            prepared_tokens_per_item = None

        try:
            # The Rust gateway publishes only the raw SDK options to the
            # queue, so — unlike the single-server HTTP path (api.encode) —
            # profile ``adapter_options.runtime`` defaults (query_template,
            # default_instruction, pooling, normalize, …) are not yet merged
            # in. Merge them here so the adapter sees the same effective
            # options regardless of ingress; without this, instruction-tuned
            # embedders silently lose their query template on the cluster
            # path (#1489). An unknown profile name raises ValueError, which
            # the surrounding except turns into per-item failures.
            # The PROFILE, not the raw request options, is what
            # `resolve_encode_output_types` needs: a profile may expose a
            # postprocessed response type the adapter never emits (MuVERA
            # returns dense over multivector). Resolving it here keeps the
            # queue path identical to the HTTP one.
            options, selected_profile = merge_runtime_options_with_profile(config, request_options)
            resolve_peft_lora_options(options, selected_profile, request_options, lambda: self._registry.get(model_id))
            adapter_output_types, response_output_types = resolve_encode_output_types(
                config,
                output_types,
                selected_profile,
                options,
            )
            formatted_outputs, timing = await EncodePipeline.run_encode(
                registry=self._registry,
                model=model_id,
                items=server_items,
                output_types=adapter_output_types,
                instruction=instruction,
                config=config,
                is_query=is_query,
                options=options,
                prepared_tokens_per_item=prepared_tokens_per_item,
                response_output_types=response_output_types,
                preformed_batch=True,
            )

            if len(formatted_outputs) != len(good_group):
                # Output/input length mismatch means the adapter
                # silently dropped items. Surface as a per-item error
                # rather than publishing empty success results.
                logger.warning(
                    "Encode sub-batch for %s returned %d outputs for %d items — emitting per-item errors",
                    model_id,
                    len(formatted_outputs),
                    len(good_group),
                )
                for bi in good_group:
                    outcomes[bi.work_item_id] = _error_outcome(
                        bi,
                        _INFERENCE_ERROR_CODE,
                        "adapter returned fewer outputs than items",
                    )
            else:
                # Authoritative unit counts for metering: per-item real
                # tokenizer counts recorded by the pipeline during
                # tokenization (see ``RequestTiming.input_token_counts``).
                # ``None`` (image path / char-count estimators) leaves
                # ``ItemOutcome.units`` unset so downstream usage consumers
                # can reject missing evidence rather than consume estimates.
                token_counts = timing.input_token_counts
                if token_counts is not None and len(token_counts) != len(good_group):
                    token_counts = None  # misaligned — never mis-attribute counts
                # Items whose text was cut to the model's window carry
                # ``truncated: true``. Rare by construction, so they take the
                # Python-framed path below, which can add the field; every
                # other item keeps the Rust-framed fast path unchanged.
                truncated_flags = timing.input_truncated
                if truncated_flags is not None and len(truncated_flags) != len(good_group):
                    truncated_flags = None
                # Authoritative per-image counts for the §7 "$ per image"
                # dimension: any vision adapter (CLIP/SigLIP) inherits the
                # base ``count_input_images`` hook, so an image-input encode
                # bills per image the same way a text encode bills per
                # token. ``None`` (adapter evicted, or an all-text batch)
                # leaves ``images`` unset. Aligned 1:1 with ``server_items``
                # (== ``good_group`` order).
                try:
                    encode_adapter = self._registry.get(model_id)
                except KeyError:
                    encode_adapter = None
                image_counts = _encode_image_counts(
                    timing,
                    encode_adapter,
                    server_items,
                    len(good_group),
                )
                for idx, bi in enumerate(good_group):
                    raw_output: RawOutput | None = None
                    result_msgpack: bytes | None = None
                    item_truncated = truncated_flags is not None and truncated_flags[idx]
                    # Dispatch by the single declared output type —
                    # the v1 wire contract is exactly one variant
                    # per ``RawOutput``. Multi-output items (no
                    # single key matches) and adapter outputs that
                    # don't pass the per-helper safety rules drop
                    # to the legacy ``_wrap_encode_output`` path
                    # below.
                    if item_truncated:
                        raw_output = None
                    elif response_output_types == ["dense"]:
                        raw_output = _maybe_dense_raw_output(
                            formatted_outputs[idx],
                            config,
                            response_output_types,
                        )
                    elif response_output_types == ["sparse"]:
                        raw_output = _maybe_sparse_raw_output(
                            formatted_outputs[idx],
                            config,
                            response_output_types,
                        )
                    elif response_output_types == ["multivector"]:
                        raw_output = _maybe_multivector_raw_output(
                            formatted_outputs[idx],
                            config,
                            response_output_types,
                            f16_bytes=f16_bytes,
                        )
                    if raw_output is None:
                        output = _wrap_encode_output(formatted_outputs[idx], config)
                        # Echo the caller's item id (G2b, P2.8 finding): the
                        # HTTP path stamps ``result["id"] = item.id`` in
                        # ``api.encode._build_response_items`` and the SDK
                        # copies it back (``parse_encode_results``), but the
                        # queue-path result blob dropped it. Bake it into the
                        # legacy blob here so it round-trips like SCORE's
                        # ``item_id``. The RawOutput fast paths carry the id
                        # at framing time instead (frame_raw_output on the
                        # lane); this branch is the multi-output / non-f32
                        # fallback.
                        item_id = server_items[idx].id
                        if item_id is not None:
                            output = {"id": item_id, **output}
                        if item_truncated:
                            output["truncated"] = True
                        result_msgpack = pack_msgpack(output, use_bin_type=True)
                    outcomes[bi.work_item_id] = ItemOutcome(
                        work_item_id=bi.work_item_id,
                        request_id=bi.request_id,
                        item_index=bi.item_index,
                        disposition="publish_and_ack",
                        result_msgpack=result_msgpack,
                        raw_output=raw_output,
                        inference_ms=timing.inference_ms,
                        tokenization_ms=timing.tokenization_ms if timing.tokenization_ms > 0 else None,
                        postprocessing_ms=timing.postprocessing_ms if timing.postprocessing_ms > 0 else None,
                        units=_encode_units(
                            token_counts[idx] if token_counts is not None else None,
                            image_counts[idx] if image_counts is not None else None,
                        ),
                    )
        except LoraSelectionError as e:
            # The whole group selects this LoRA, so a narrower group fails the same way.
            for bi in good_group:
                outcomes[bi.work_item_id] = _inference_exception_outcome(bi, e)
        except InvalidInputError as e:
            # One caller's malformed input must not fail its co-batched
            # siblings. A dynamic sub-group fuses items from DIFFERENT API
            # requests, and an adapter-level validation error (an undecodable
            # video, a broken decoder wheel) is raised for the whole
            # ``run_encode`` call, so attributing it to every item would 400
            # tenants whose input was fine.
            await self._isolate_encode_invalid_input(
                model_id=model_id,
                config=config,
                good_group=good_group,
                output_types=output_types,
                instruction=instruction,
                is_query=is_query,
                request_options=request_options,
                outcomes=outcomes,
                error=e,
                isolation=isolation,
                depth=depth,
                f16_bytes=f16_bytes,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("Encode sub-batch failed for model %s: %s", model_id, e)
            for bi in good_group:
                outcomes[bi.work_item_id] = _inference_exception_outcome(bi, e)

    async def _isolate_encode_invalid_input(
        self,
        *,
        model_id: str,
        config: Any,
        good_group: list[EncodeBatchItem],
        output_types: list[str],
        instruction: str | None,
        is_query: bool,
        request_options: dict[str, Any],
        outcomes: dict[str, ItemOutcome],
        error: InvalidInputError,
        isolation: _IsolationBudget,
        depth: int,
        f16_bytes: bool = False,
    ) -> None:
        """Fail only the request that supplied the malformed input.

        Mirrors ``BatchExecutor._isolate_invalid_input`` (core/worker/
        oom_recovery.py), which gives the worker-batched path exactly this
        guarantee. The direct-adapter path had no equivalent, so a single
        undecodable video 400'd every co-batched tenant.

        Split by request identity — a multi-item request stays atomic, matching
        the worker-batched semantics — and re-run each half. The recursion
        narrows onto the offending request, which alone takes the typed
        INVALID_INPUT outcome; a group that is already one request is failed
        directly, which is the terminal case.

        Cost depends on WHY the input was rejected, and the two cases differ by
        an order of magnitude:

        * **Input-specific** (one caller's undecodable video) — only the half
          containing it fails, so the recursion is a true binary search and
          isolating one bad request out of ``R`` costs ~2*log2(R) passes. This
          is the case isolation exists for.
        * **Environmental** (``_load_decoder`` raising because the GPU image's
          OpenCV wheel is broken) — EVERY video-carrying request fails, so both
          halves fail at every level and unbounded bisection would degenerate
          to ~2R passes, all serialized on the single-threaded inference
          executor. Multiplying occupancy during an image-wide outage is the
          opposite of useful.

        ``isolation`` bounds that: the batch shares one re-run budget, and once
        it is spent the remaining requests get an inference error, never
        INVALID_INPUT: they were not run again, so nothing says that their own
        input is wrong. One bad request never approaches the budget; several in
        one large batch can. Each split logs its depth and the budget left, so
        the amplification is measurable in production.
        """
        request_ids = list(dict.fromkeys(bi.request_id for bi in good_group))
        if len(request_ids) <= 1:
            for bi in good_group:
                outcomes[bi.work_item_id] = _inference_exception_outcome(bi, error)
            return

        logger.warning(
            "Invalid input in a fused encode sub-group for %s (%d requests, %d items, depth %d, "
            "%d isolation passes left) — re-running both halves to isolate the offending "
            "request: %s",
            model_id,
            len(request_ids),
            len(good_group),
            depth,
            isolation.remaining,
            error,
        )
        left_ids = set(request_ids[: len(request_ids) // 2])
        halves = (
            [bi for bi in good_group if bi.request_id in left_ids],
            [bi for bi in good_group if bi.request_id not in left_ids],
        )
        for half in halves:
            # One unit per RE-ENCODE PASS, which is the quantity that occupies
            # the inference executor — not per split, which would licence twice
            # as many.
            if not isolation.spend():
                logger.warning(
                    "Encode isolation budget exhausted for %s at depth %d — failing %d "
                    "request(s) (%d items) directly without re-encoding: %s",
                    model_id,
                    depth,
                    len({bi.request_id for bi in half}),
                    len(half),
                    error,
                )
                for bi in half:
                    outcomes[bi.work_item_id] = _error_outcome(bi, _INFERENCE_ERROR_CODE, _ERR_NOT_ISOLATED)
                continue
            await self._run_encode_group(
                model_id=model_id,
                config=config,
                group=half,
                output_types=output_types,
                instruction=instruction,
                is_query=is_query,
                request_options=request_options,
                outcomes=outcomes,
                isolation=isolation,
                depth=depth + 1,
                f16_bytes=f16_bytes,
            )

    # -- Score -------------------------------------------------------------

    async def process_score_batch(self, req: ProcessScoreBatchRequest) -> BatchOutcome:
        """Run one caller-formed score batch from sidecar IPC or Modal-native execution.

        The worker-sidecar owns queue batching and scheduling. Python prepares
        each score work item and executes it through ModelWorker's pre-formed
        batch entrypoint so it does not re-enter the Python BatchFormer.
        """
        model_id = req.model_id
        if not req.items:
            return BatchOutcome(outcomes=[])

        if worker_telemetry_enabled():
            worker_telemetry().runtime_batch_dispatched(
                operation="score",
                model=model_id,
                profile=self._batch_profile(req.items),
                total_items=len(req.items),
                subgroup_sizes=self._score_sub_group_sizes(req.items),
            )

        try:
            worker = await self._registry.start_worker(model_id)
            config = self._registry.get_config(model_id)
        except (KeyError, RuntimeError) as e:
            logger.info("Model %s not available for score: %s — NAKing", model_id, e)
            return BatchOutcome(outcomes=[_nak_outcome(bi) for bi in req.items])

        outcomes: dict[str, ItemOutcome] = {}
        requests: list[PreformedScoreRequest] = []
        request_context: list[tuple[ScoreBatchItem, Item, list[Item]]] = []

        for bi in req.items:
            try:
                options, selected_profile = merge_runtime_options_with_profile(config, bi.options)
                resolve_peft_lora_options(options, selected_profile, bi.options, lambda: self._registry.get(model_id))
                query_item = decode_item(bi.query_item, "query")
                score_items = [decode_item(it, f"items[{index}]") for index, it in enumerate(bi.score_items)]

                prepared_items, timing = build_score_prepared_items_timed(query_item, score_items)

                requests.append(
                    PreformedScoreRequest(
                        prepared_items=prepared_items,
                        query=query_item,
                        items=score_items,
                        instruction=bi.instruction,
                        options=options,
                        request_id=bi.request_id,
                        timing=timing,
                    )
                )
                request_context.append((bi, query_item, score_items))
            except Exception as e:  # noqa: BLE001
                logger.warning("Score preparation failed for %s: %s", bi.work_item_id, e)
                outcomes[bi.work_item_id] = _inference_exception_outcome(bi, e)

        # Adapter for the metering backfill (§7.3). Read via the registry — the
        # same sync accessor the encode seam uses — so a reranker that owns its
        # tokenization can re-derive real per-pair counts. ``None`` (evicted
        # mid-batch) leaves the counts absent.
        try:
            score_adapter = self._registry.get(model_id)
        except KeyError:
            score_adapter = None

        if requests:
            try:
                futures = await worker.submit_score_preformed_batch(requests)
                results = await asyncio.gather(*futures, return_exceptions=True)
            except Exception as e:  # noqa: BLE001
                logger.warning("Score batch failed for model %s: %s", model_id, e)
                for bi, _query_item, _score_items in request_context:
                    outcomes[bi.work_item_id] = _inference_exception_outcome(bi, e)
            else:
                for (bi, query_item, score_items), result in zip(request_context, results, strict=True):
                    if isinstance(result, BaseException):
                        logger.warning("Score failed for %s: %s", bi.work_item_id, result)
                        outcomes[bi.work_item_id] = _inference_exception_outcome(bi, result)
                    else:
                        _backfill_score_units(score_adapter, bi, query_item, score_items, result)
                        outcomes[bi.work_item_id] = _score_success_outcome(
                            score_adapter,
                            bi,
                            query_item,
                            score_items,
                            result,
                        )

        return BatchOutcome(outcomes=[outcomes[bi.work_item_id] for bi in req.items])

    # -- Extract -----------------------------------------------------------

    async def process_extract_batch(self, req: ProcessExtractBatchRequest) -> BatchOutcome:
        """Run one caller-formed extract batch from sidecar IPC or Modal-native execution."""
        model_id = req.model_id
        if not req.items:
            return BatchOutcome(outcomes=[])

        if worker_telemetry_enabled():
            worker_telemetry().runtime_batch_dispatched(
                operation="extract",
                model=model_id,
                profile=self._batch_profile(req.items),
                total_items=len(req.items),
                subgroup_sizes=self._extract_sub_group_sizes(req.items),
            )

        try:
            worker = await self._registry.start_worker(model_id)
            config = self._registry.get_config(model_id)
        except (KeyError, RuntimeError) as e:
            logger.info("Model %s not available for extract: %s — NAKing", model_id, e)
            return BatchOutcome(outcomes=[_nak_outcome(bi) for bi in req.items])

        outcomes: dict[str, ItemOutcome] = {}
        grouped_requests: dict[str | None, list[PreformedExtractRequest]] = {}
        # Carry the decoded ``Item`` alongside each ``ExtractBatchItem`` so the
        # success path can bill vision extract (Florence-2) per image via the
        # adapter's ``count_input_images`` hook (§7 "$ per image").
        grouped_context: dict[str | None, list[tuple[ExtractBatchItem, Item]]] = {}

        # Adapter for the per-image metering seam (§7), read via the registry —
        # the same sync accessor the encode/score seams use. ``None`` (evicted
        # mid-batch) simply leaves the images dimension unset.
        try:
            extract_adapter = self._registry.get(model_id)
        except KeyError:
            extract_adapter = None
        shares = getattr(extract_adapter, "extract_groups_share_one_call", None)
        try:
            shares_one_call = callable(shares) and shares() is True
        except Exception:  # noqa: BLE001 - a broken hint keeps one batch per LoRA
            shares_one_call = False

        for bi in req.items:
            try:
                # Reject before the worker walks the schema to build its
                # batching key (same bounds as the HTTP ExtractParams check).
                if bi.output_schema is not None and (schema_error := output_schema_shape_error(bi.output_schema)):
                    raise InvalidInputError(schema_error)
                if bi.labels is not None and len(bi.labels) > MAX_EXTRACT_LABELS:
                    raise InvalidInputError(f"Field 'labels' must contain at most {MAX_EXTRACT_LABELS} labels")
                options, selected_profile = merge_runtime_options_with_profile(config, bi.options)
                resolve_peft_lora_options(options, selected_profile, bi.options, lambda: self._registry.get(model_id))
                # Same precedence as the HTTP extract path: the request's own
                # instruction, else one from the options (profile defaults
                # included).
                instruction = bi.instruction if bi.instruction is not None else options.get("instruction")
                if instruction is not None and not isinstance(instruction, str):
                    raise InvalidInputError("instruction must be a string")
                # Also rejects an item over the text size bound (as the HTTP
                # ExtractRequest does) before any cost estimate or adapter sees it.
                server_item = decode_item(bi.item, f"items[{bi.item_index}]")
                timing = RequestTiming()
                timing.start_tokenization()
                if bi.prepared_audio is not None:
                    audio = bi.prepared_audio
                    _validate_prepared_audio(audio)
                    payload = AudioPayload(
                        pcm_s16le=audio.pcm_s16le,
                        sample_rate=audio.sample_rate,
                        sample_count=audio.sample_count,
                        duration_ms=audio.duration_ms,
                        source_sample_rate=audio.source_sample_rate,
                        source_sample_count=audio.source_sample_count,
                        source_channels=audio.source_channels,
                        container=audio.container,
                    )
                    prepared_items = [
                        AudioPreparedItem(payload=payload, cost=payload.duration_cost_ms, original_index=0)
                    ]
                else:
                    # Match the in-process HTTP extract path: vision adapters
                    # consume their registered image preprocessor payloads,
                    # not cost-only batching placeholders. Passing an
                    # ExtractPreparedItem to a payload-aware adapter makes a
                    # valid image look like an empty preprocessed batch (and
                    # caused Grounding DINO / OWLv2 to return ``objects: []``
                    # without ever running inference).
                    preprocessor_registry = getattr(self._registry, "preprocessor_registry", None)
                    has_image_preprocessor = False
                    if preprocessor_registry is not None and server_item.images:
                        try:
                            has_image_preprocessor = preprocessor_registry.has_preprocessor(model_id, "image") is True
                        except (AttributeError, TypeError):
                            pass

                    if has_image_preprocessor and preprocessor_registry is not None:
                        task = options.get("task") if options else None
                        prepared_batch = await preprocessor_registry.prepare(
                            model_id,
                            [server_item],
                            config,
                            instruction=instruction,
                            task=task,
                        )
                        prepared_items = prepared_batch.items
                    else:
                        # Batching proxy only; authoritative text/page billing
                        # comes from the adapter's ExtractOutput unit counts.
                        # The sidecar sizes queue batches (cost 1 per extract item); this cost does not.
                        item_costs = await adapter_extract_item_costs_off_loop(
                            extract_adapter,
                            [server_item],
                            labels=bi.labels,
                            output_schema=bi.output_schema,
                            instruction=instruction,
                            options=options,
                        )
                        prepared_items = build_extract_prepared_items([server_item], item_costs=item_costs)
                timing.end_tokenization()

                # An adapter that answers a mixed-LoRA batch in one engine call keeps it
                # whole; each request still carries its LoRA in ``options``.
                lora = None if shares_one_call else self._extract_lora(options)
                grouped_requests.setdefault(lora, []).append(
                    PreformedExtractRequest(
                        prepared_items=prepared_items,
                        items=[server_item],
                        labels=bi.labels,
                        output_schema=bi.output_schema,
                        instruction=instruction,
                        options=options,
                        request_id=bi.request_id,
                        timing=timing,
                    )
                )
                grouped_context.setdefault(lora, []).append((bi, server_item))
            except Exception as e:  # noqa: BLE001
                logger.warning("Extract preparation failed for %s: %s", bi.work_item_id, e)
                outcomes[bi.work_item_id] = _inference_exception_outcome(bi, e)

        async def run_lora_group(lora: str | None, requests_for_lora: list[PreformedExtractRequest]) -> None:
            context = grouped_context[lora]
            try:
                futures = await worker.submit_extract_preformed_batch(requests_for_lora, lora=lora)
                results = await asyncio.gather(*futures, return_exceptions=True)
            except Exception as e:  # noqa: BLE001
                logger.warning("Extract batch failed for model %s: %s", model_id, e)
                for bi, _server_item in context:
                    outcomes[bi.work_item_id] = _inference_exception_outcome(bi, e)
            else:
                for (bi, server_item), result in zip(context, results, strict=True):
                    if isinstance(result, BaseException):
                        logger.warning("Extract failed for %s: %s", bi.work_item_id, result)
                        outcomes[bi.work_item_id] = _inference_exception_outcome(bi, result)
                    else:
                        outcomes[bi.work_item_id] = _extract_success_outcome(extract_adapter, bi, server_item, result)

        await _run_groups(
            [functools.partial(run_lora_group, lora, requests) for lora, requests in grouped_requests.items()],
            concurrently=self._worker_dispatch_width(model_id) > 1,
        )

        return BatchOutcome(outcomes=[outcomes[bi.work_item_id] for bi in req.items])


async def _run_groups(runs: Sequence[Callable[[], Awaitable[None]]], *, concurrently: bool) -> None:
    """Run one batch's sub-groups, side by side when the worker runs several batches at once.

    A worker with a dispatch width above 1 fronts an engine that batches
    continuously, so groups sent together share its batches: the groups of
    an adapter that selects LoRA per request are its LoRAs.
    """
    if concurrently and len(runs) > 1:
        await asyncio.gather(*(run() for run in runs))
        return
    for run in runs:
        await run()


def _validate_prepared_audio(audio: Any) -> None:
    if audio.sample_rate != _CANONICAL_AUDIO_SAMPLE_RATE:
        msg = f"prepared audio sample_rate must be 16000, got {audio.sample_rate}"
        raise ValueError(msg)
    if not _MIN_AUDIO_SAMPLE_RATE <= audio.source_sample_rate <= _MAX_AUDIO_SAMPLE_RATE:
        msg = "prepared audio source_sample_rate must be between 8000 and 48000"
        raise ValueError(msg)
    if not 1 <= audio.source_channels <= _MAX_AUDIO_CHANNELS:
        msg = "prepared audio source_channels must be 1 or 2"
        raise ValueError(msg)
    if audio.container not in _AUDIO_CONTAINERS:
        msg = f"prepared audio container is unsupported: {audio.container!r}"
        raise ValueError(msg)
    if audio.sample_count <= 0 or audio.source_sample_count <= 0 or audio.duration_ms <= 0:
        msg = "prepared audio sample counts and duration_ms must be positive"
        raise ValueError(msg)
    if audio.duration_ms > _MAX_AUDIO_DURATION_MS:
        msg = f"prepared audio duration_ms exceeds {_MAX_AUDIO_DURATION_MS}"
        raise ValueError(msg)
    if audio.sample_count > _MAX_AUDIO_CANONICAL_SAMPLES:
        msg = "prepared audio canonical sample_count exceeds the bounded duration"
        raise ValueError(msg)
    if len(audio.pcm_s16le) != audio.sample_count * 2:
        msg = "prepared audio PCM byte length does not match sample_count"
        raise ValueError(msg)
    expected_duration_ms = (
        audio.source_sample_count * 1_000 + audio.source_sample_rate - 1
    ) // audio.source_sample_rate
    if audio.duration_ms != expected_duration_ms:
        msg = "prepared audio duration_ms does not match source_sample_count"
        raise ValueError(msg)


def _per_item_image_counts(adapter: Any, items: list[Item], expected_len: int) -> list[int] | None:
    """Per-item authoritative input-image counts via the adapter's shared
    ``count_input_images`` hook (§7 "$ per image").

    Returns ``None`` — leaving the images dimension unset so the metering edge
    stays on its token/reserve basis — on a missing adapter or any misaligned /
    malformed list, so a per-image count is never mis-attributed. Never raises:
    metering must not fail inference.
    """
    if adapter is None:
        return None
    try:
        counts = adapter.count_input_images(items)
    except Exception:  # noqa: BLE001 — metering must never fail inference
        return None
    if (
        isinstance(counts, list)
        and len(counts) == expected_len
        and all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in counts)
    ):
        return counts
    return None


def _encode_image_counts(
    timing: RequestTiming,
    adapter: Any,
    items: list[Item],
    expected_len: int,
) -> list[int | None] | None:
    """Per-item billable image counts for one encode sub-batch (§7).

    Prefers the count the adapter recorded for the frames/images it ACTUALLY
    processed (``RequestTiming.input_image_counts``, stamped by the pipeline
    from ``EncodeOutput.extra``): sampled video frames bill as ``images``, and
    only the adapter knows how many frames compressed video bytes decoded to.
    Falls back to the wire-derived ``count_input_images`` hook, which is exact
    for every adapter whose billable images are its submitted images.

    A video-carrying item is NOT such an item: the hook sees opaque compressed
    bytes and would score the sampled frames as zero. So when the authoritative
    stamp is missing, video items are left ``None`` (fail closed — settlement
    then refuses the item for want of evidence) while every other item keeps
    its exact wire-derived count.

    A ZERO stamped for a video item is treated the same way, on BOTH branches.
    Zero frames is not a billable count for a clip that was admitted against a
    32-frame budget — it is the absence of evidence, and it reaches
    ``_encode_units`` as a dropped ``images`` dimension, which is exactly what
    the reservation planned for. The two branches therefore state ONE rule
    rather than two: "a video item bills only on a positive authoritative frame
    count". The managed gateway happens to fault such a result closed anyway
    (``meter.rs`` rejects a successful result with no authoritative units), but
    this function must not lean on a guard that lives one process away and does
    not cover every consumer of these counts.
    """
    counts = timing.input_image_counts
    if counts is not None and len(counts) == expected_len:
        return [
            None if (count == 0 and item.video is not None) else count
            for item, count in zip(items, counts, strict=True)
        ]
    wire_counts = _per_item_image_counts(adapter, items, expected_len)
    if wire_counts is None:
        return None
    return [None if item.video is not None else count for item, count in zip(items, wire_counts, strict=True)]


def _encode_units(token_count: int | None, image_count: int | None) -> UnitCounts | None:
    """Assemble one encode item's ``UnitCounts`` from its authoritative token
    and image counts.

    ``images`` is set only when present and positive. ``input_tokens`` is set
    when positive, and ALSO when it is an authoritative ZERO — a ``0`` on an
    item that reports a positive image count (#2538).

    That zero is the emitter half of the settlement witness. SigLIP/CLIP let
    ``has_images`` win over ``has_text``, so an item carrying BOTH takes the
    image tower and consumes exactly zero text tokens; but the gateway reserved
    ``input_tokens`` for it off text PRESENCE
    (``dispatcher::carries_tokenizable_text``). Dropping the zero here leaves
    the dimension ABSENT from the terminal, and settlement then faults the whole
    dispatch as reserved-but-missing — a 500 with zero debit after the GPU
    already ran, which is the defect in #2538.

    The zero is emitted ONLY under the image witness, byte for byte the rule
    ``meter::zero_is_authoritative`` and the control plane's
    ``_zero_is_authoritative`` apply on the other side of the boundary. A zero
    with no images is still dropped, so a tokenizer that counted nothing on a
    text item keeps failing closed exactly as before.

    Nothing bills less: a zero contributes no credits either way, and the only
    behaviour that changes is a settlement that used to FAULT (billing nothing)
    now releasing that dimension and billing the images. An item with neither
    dimension yields ``None``, so its counts are absent.
    """
    images = image_count if (image_count is not None and image_count > 0) else None
    if token_count is not None and token_count > 0:
        tokens: int | None = token_count
    elif token_count == 0 and images is not None:
        tokens = 0
    else:
        tokens = None
    if tokens is None and images is None:
        return None
    return UnitCounts(input_tokens=tokens, images=images)


def _with_images(units: UnitCounts | None, image_count: int | None) -> UnitCounts | None:
    """Fold an authoritative image count into an existing ``UnitCounts`` (§7
    "$ per image"), minting one when only images are present.

    ``image_count`` of ``None`` / ``<= 0`` is a no-op (never emits ``images=0``)
    so text extract (GLiNER, …) is unchanged.
    """
    if image_count is None or image_count <= 0:
        return units
    if units is None:
        return UnitCounts(images=image_count)
    return UnitCounts(
        input_tokens=units.input_tokens,
        pairs=units.pairs,
        pages=units.pages,
        images=image_count,
        audio_ms=units.audio_ms,
    )


def _with_input_tokens(units: UnitCounts | None, token_count: int) -> UnitCounts:
    """Set an authoritative input-token count while preserving other units."""
    if units is None:
        return UnitCounts(input_tokens=token_count)
    return msgspec.structs.replace(units, input_tokens=token_count)


def _with_pages(units: UnitCounts | None, page_count: int | None) -> UnitCounts | None:
    """Fold an authoritative page count into an existing ``UnitCounts`` — the §7
    canonical parse/OCR dimension ("$ per 1k pages") — minting one when only
    pages are present.

    ``None`` is a no-op; authoritative zero remains present so a parser that
    failed before processing its first page releases the admission reserve.
    Preserves the token and image dimensions so folds compose in any order.
    """
    if page_count is None:
        return units
    if units is None:
        return UnitCounts(pages=page_count)
    return UnitCounts(
        input_tokens=units.input_tokens,
        pairs=units.pairs,
        pages=page_count,
        images=units.images,
        audio_ms=units.audio_ms,
    )


def _with_audio_ms(units: UnitCounts | None, audio_ms: int | None) -> UnitCounts | None:
    """Fold an authoritative accepted-audio duration into ``UnitCounts``.

    The duration is exact integer milliseconds produced by the media
    preprocessing boundary, not a container-duration estimate. ``None`` means
    the item is not audio; every supplied value must fit the unsigned wire
    domain and be positive. Invalid values fail closed before a successful
    result can leave the worker.
    """
    if audio_ms is None:
        return units
    if not isinstance(audio_ms, int) or isinstance(audio_ms, bool) or audio_ms <= 0 or audio_ms > (1 << 64) - 1:
        raise ValueError("audio_ms must be a positive u64 integer")
    if units is None:
        return UnitCounts(audio_ms=audio_ms)
    return UnitCounts(
        input_tokens=units.input_tokens,
        pairs=units.pairs,
        pages=units.pages,
        images=units.images,
        audio_ms=audio_ms,
    )


def _output_token_total(counts: Any, expected_len: int) -> int | None:
    """Sum adapter-surfaced per-item generated-token counts for one work item.

    ``None`` -- the dimension stays unset, never estimated -- unless the list
    is aligned 1:1 with the item's outputs and holds non-negative ints.
    """
    if not isinstance(counts, list) or len(counts) != expected_len:
        return None
    if not all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in counts):
        return None
    return sum(counts)


def _with_output_tokens(units: UnitCounts | None, output_tokens: int | None) -> UnitCounts | None:
    """Fold an authoritative generated-token count into ``UnitCounts``.

    ``None`` is a no-op. A zero is kept: an extractor that decoded nothing for
    the item made a real observation.
    """
    if output_tokens is None:
        return units
    if units is None:
        return UnitCounts(output_tokens=output_tokens)
    return msgspec.structs.replace(units, output_tokens=output_tokens)


def _page_total(pages: Any, expected_len: int) -> int | None:
    """Sum an adapter-surfaced per-item page list (``ExtractOutput.pages``) into a
    single billable page count for the work item.

    Returns ``None`` — leaving the pages dimension unset, with no estimate in its
    place — unless the list is well-formed (aligned 1:1 with
    the item's outputs and non-negative ints). A valid zero remains authoritative;
    malformed data is dropped rather than mis-attributed.
    """
    if not isinstance(pages, list) or len(pages) != expected_len:
        return None
    if not all(isinstance(p, int) and not isinstance(p, bool) and p >= 0 for p in pages):
        return None
    return sum(pages)


def _image_total(images: Any, expected_len: int) -> int | None:
    """Sum authoritative per-pair image counts for one score work item."""
    if not isinstance(images, list) or len(images) != expected_len:
        return None
    if not all(isinstance(image, int) and not isinstance(image, bool) and image >= 0 for image in images):
        return None
    total = sum(images)
    return total if total > 0 else None


def _units_from_token_counts(counts: Any, expected_len: int) -> UnitCounts | None:
    """Sum authoritative per-item token counts into a work item's ``UnitCounts``.

    Mirrors the encode metering contract (§7.3): billing counts, never
    estimates. Returns ``None`` — leaving ``ItemOutcome.units`` unset, with no
    estimate in its place — unless the adapter
    surfaced a well-formed list aligned 1:1 with the item's outputs. A
    misaligned or malformed list is dropped rather than mis-attributed.
    """
    if not isinstance(counts, list) or len(counts) != expected_len:
        return None
    if not all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in counts):
        return None
    return UnitCounts(input_tokens=sum(int(c) for c in counts))


def _content_token_total(content: Any, input_tokens: Any, expected_len: int) -> int | None:
    """Sum per-pair caller-content token counts for one score work item.

    Every pair must carry a well-formed count no larger than its own input
    count; anything else leaves the dimension unset rather than attributing a
    partial or inconsistent sum.
    """
    if not isinstance(content, list) or not isinstance(input_tokens, list):
        return None
    if len(content) != expected_len or len(input_tokens) != expected_len:
        return None
    for count, total in zip(content, input_tokens, strict=True):
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            return None
        if not isinstance(total, int) or isinstance(total, bool) or count > total:
            return None
    return sum(content)


def _backfill_score_units(
    adapter: Any,
    bi: ScoreBatchItem,
    query_item: Item,
    score_items: list[Item],
    worker_result: Any,
) -> None:
    """Shared metering seam: stamp authoritative per-pair token counts onto the
    ``ScoreOutput`` when the reranker did not surface them itself.

    Rerankers that own their tokenization but don't populate
    ``ScoreOutput.input_token_counts`` (every flash cross-encoder) otherwise
    leave the meter blind. The base ``count_pair_input_tokens`` hook recovers
    the real joint (query, doc) lengths with the adapter's own tokenizer — the
    §7.3 basis the in-tree ``cross_encoder`` already surfaces. Pure fallback:
    never overwrites counts an adapter already produced (so bge-m3 / cross_encoder
    keep their exact values), and a ``None`` recovery (server-backed adapters)
    leaves the counts absent.
    """
    if adapter is None:
        return
    output = getattr(worker_result, "output", None)
    if output is None or getattr(output, "input_token_counts", None) is not None:
        return
    try:
        counts = adapter.count_pair_input_tokens(query_item, score_items, instruction=bi.instruction)
    except Exception:  # noqa: BLE001 — metering must never fail inference
        return
    if (
        isinstance(counts, list)
        and len(counts) == output.batch_size
        and all(isinstance(count, int) and not isinstance(count, bool) for count in counts)
    ):
        output.input_token_counts = counts


def _per_pair_image_counts(
    adapter: Any,
    query_item: Item,
    score_items: list[Item],
    expected_len: int,
    *,
    instruction: str | None = None,
) -> list[int] | None:
    """Return exact adapter-owned image counts for scored query/doc pairs.

    A vision reranker may consume only a subset of supplied images. Missing,
    misaligned, or malformed evidence leaves the images dimension unset so a
    count can never be attributed to the wrong pair. Metering must not fail an
    otherwise successful inference.
    """
    if adapter is None:
        return None
    try:
        counts = adapter.count_pair_input_images(query_item, score_items, instruction=instruction)
    except Exception:  # noqa: BLE001 — metering must never fail inference
        return None
    if (
        isinstance(counts, list)
        and len(counts) == expected_len
        and all(isinstance(count, int) and not isinstance(count, bool) and count >= 0 for count in counts)
    ):
        return counts
    return None


def _score_success_outcome(
    adapter: Any,
    bi: ScoreBatchItem,
    query_item: Item,
    score_items: list[Item],
    worker_result: Any,
) -> ItemOutcome:
    score_output = worker_result.output
    raw_scores = [float(score_output.scores[i]) for i in range(score_output.batch_size)]
    item_ids: list[str] = [
        (sid if (sid := score_items[i].id) is not None else f"item-{i}") for i in range(score_output.batch_size)
    ]
    # Authoritative unit counts (§7.3): the reranker tokenizes each (query, doc)
    # pair, and the score handler carries those real per-pair counts on the
    # assembled ScoreOutput. Bill their sum — the total input tokens the model
    # processed for this query × N-docs work item — as $/1M input tokens
    # (§7.1). ``None`` (char-proxy rerankers) leaves units unset so downstream
    # usage consumers can reject missing evidence rather than consume estimates.
    units = _units_from_token_counts(
        getattr(score_output, "input_token_counts", None),
        score_output.batch_size,
    )
    units = _with_images(
        units,
        _image_total(getattr(score_output, "input_image_counts", None), score_output.batch_size),
    )
    # One successful score output contains exactly one result for each
    # query-document pair the reranker processed. This cardinality is
    # authoritative even when the adapter cannot surface tokenizer counts.
    if units is None:
        units = UnitCounts(pairs=score_output.batch_size)
    else:
        units = UnitCounts(
            input_tokens=units.input_tokens,
            pairs=score_output.batch_size,
            pages=units.pages,
            images=units.images,
            audio_ms=units.audio_ms,
        )
    image_counts = _per_pair_image_counts(
        adapter,
        query_item,
        score_items,
        score_output.batch_size,
        instruction=bi.instruction,
    )
    units = _with_images(units, sum(image_counts) if image_counts is not None else None)
    content_tokens = _content_token_total(
        getattr(score_output, "content_token_counts", None),
        getattr(score_output, "input_token_counts", None),
        score_output.batch_size,
    )
    if content_tokens is not None and units is not None and units.input_tokens is not None:
        units = msgspec.structs.replace(units, content_input_tokens=content_tokens)

    # Score output is always Rust-frameable: the Python and Rust
    # sort/rank paths produce byte-identical results (see the
    # parity test in ``test_queue_executor_stage1d.py``).
    # Rust-side framing is unconditional for score; the Python-framed fallback
    # sort+pack lives only as a doc-comment record of what
    # ``sie_server_sidecar::output::build_score_payload`` mirrors.
    raw_output: RawOutput | None = RawOutput(
        score=ScoreOutputRaw(scores=raw_scores, item_ids=item_ids),
    )
    result_msgpack: bytes | None = None

    return ItemOutcome(
        work_item_id=bi.work_item_id,
        request_id=bi.request_id,
        item_index=bi.item_index,
        disposition="publish_and_ack",
        result_msgpack=result_msgpack,
        raw_output=raw_output,
        inference_ms=worker_result.timing.inference_ms,
        tokenization_ms=worker_result.timing.tokenization_ms if worker_result.timing.tokenization_ms > 0 else None,
        postprocessing_ms=worker_result.timing.postprocessing_ms
        if worker_result.timing.postprocessing_ms > 0
        else None,
        units=units,
    )


def _extract_success_outcome(
    adapter: Any,
    bi: ExtractBatchItem,
    server_item: Item,
    worker_result: Any,
) -> ItemOutcome:
    extract_output = worker_result.output

    # Authoritative unit counts (§7.3): the extractor tokenizes the document
    # and the extract handler carries that real per-doc count on the assembled
    # ExtractOutput. Extract work items are single-doc, so ``batch_size == 1``;
    # bill the count as $/1M input tokens (§7.1). ``None`` leaves units unset so
    # downstream usage consumers can reject missing evidence rather than use an
    # estimate.
    units = _units_from_token_counts(
        getattr(extract_output, "input_token_counts", None),
        extract_output.batch_size,
    )
    # Parse/OCR extract (docling) has no token count but parses document PAGES —
    # bill it per page (§7 "$ per 1k pages", the canonical parse dimension) from
    # the real page count the adapter surfaced on ``ExtractOutput.pages``. Folds
    # alongside any token/image count; token/vision extract (no pages) unchanged.
    units = _with_pages(units, _page_total(getattr(extract_output, "pages", None), extract_output.batch_size))
    # Vision extract (Florence-2 caption/OCR/extract) has no token count but
    # consumes image inputs — bill it per image (§7 "$ per image") via the
    # shared ``count_input_images`` hook. Folds alongside any token count;
    # text extract (GLiNER, single text doc, no images) is unchanged.
    image_counts = _per_item_image_counts(adapter, [server_item], 1)
    units = _with_images(units, image_counts[0] if image_counts is not None else None)
    # ASR extract publishes the exact source-derived integer duration carried
    # by the Rust audio boundary. It is already validated above and is never
    # rounded to seconds or minutes.
    if bi.prepared_audio is not None:
        units = _with_audio_ms(units, bi.prepared_audio.duration_ms)
    # Generative extract (SGLang vision OCR) also reports the tokens the engine
    # decoded. Folded last because the page/image/audio folds above rebuild
    # ``UnitCounts`` from the legacy fields only.
    units = _with_output_tokens(
        units,
        _output_token_total(getattr(extract_output, "output_token_counts", None), extract_output.batch_size),
    )

    extraction_results = ExtractHandler.format_output(extract_output)
    if not extraction_results:
        # Adapter returned no results for a single-item request — surface an
        # error instead of publishing an object the client reads as success.
        return _error_outcome(bi, _INFERENCE_ERROR_CODE, "adapter returned no extraction results")
    error = extraction_results[0].get("error")
    if isinstance(error, dict) and error.get("code") == ErrorCode.INPUT_TOO_LONG.value:
        # Length-rejected items have zero billable input tokens, even when an
        # adapter reports a count or cannot meter the valid siblings.
        units = _with_input_tokens(units, 0)
    item_id = server_item.id if server_item.id is not None else f"item-{bi.item_index}"
    result_msgpack = pack_msgpack({**extraction_results[0], "id": item_id}, use_bin_type=True)

    return ItemOutcome(
        work_item_id=bi.work_item_id,
        request_id=bi.request_id,
        item_index=bi.item_index,
        disposition="publish_and_ack",
        result_msgpack=result_msgpack,
        inference_ms=worker_result.timing.inference_ms,
        tokenization_ms=worker_result.timing.tokenization_ms if worker_result.timing.tokenization_ms > 0 else None,
        postprocessing_ms=worker_result.timing.postprocessing_ms
        if worker_result.timing.postprocessing_ms > 0
        else None,
        units=units,
    )


# ---------------------------------------------------------------------------
# Outcome helpers
# ---------------------------------------------------------------------------


def _nak_outcome(bi: EncodeBatchItem | ScoreBatchItem | ExtractBatchItem) -> ItemOutcome:
    return ItemOutcome(
        work_item_id=bi.work_item_id,
        request_id=bi.request_id,
        item_index=bi.item_index,
        disposition="nak_retry",
        nak_delay_ms=int(_default_nak_delay_s() * 1000),
    )


def _oom_nak_outcome(bi: EncodeBatchItem | ScoreBatchItem | ExtractBatchItem) -> ItemOutcome:
    return ItemOutcome(
        work_item_id=bi.work_item_id,
        request_id=bi.request_id,
        item_index=bi.item_index,
        disposition="nak_retry",
        nak_delay_ms=int(_oom_nak_delay_s() * 1000),
    )


def _upstream_refusal_outcome(
    bi: EncodeBatchItem | ScoreBatchItem | ExtractBatchItem, error: UpstreamUnavailableError
) -> ItemOutcome:
    """A retryable error with the upstream's wait for an item its upstream did not serve.

    The code is the single server's (``api.helpers.upstream_unavailable_exception``):
    ``MODEL_LOADING`` while the model is not ready upstream, ``QUEUE_FULL``
    otherwise. The message is fixed text.
    """
    if error.kind == "not_ready":
        code, message = ErrorCode.MODEL_LOADING, "The model is loading on its upstream, please retry"
    else:
        code, message = ErrorCode.QUEUE_FULL, f"The upstream serving the model is {error.kind}, please retry"
    return ItemOutcome(
        work_item_id=bi.work_item_id,
        request_id=bi.request_id,
        item_index=bi.item_index,
        disposition="publish_error_and_ack",
        error=message,
        error_code=code.value,
        retry_after_s=error.retry_after_s,
    )


def _inference_exception_outcome(
    bi: EncodeBatchItem | ScoreBatchItem | ExtractBatchItem,
    exc: BaseException,
) -> ItemOutcome:
    if is_oom_error(exc):
        return _oom_nak_outcome(bi)
    if isinstance(exc, WorkerDrainedError):
        # The model was evicted before this item ran. Same answer as the
        # "model evicted mid-batch" checks above: NAK so the work is
        # redelivered, rather than publishing a terminal ``inference_error``
        # for work that never started. The sidecar's preformed path does not
        # park items in a batcher today, so this arm is a contract guard
        # against a future caller that submits through the queueing path.
        return _nak_outcome(bi)
    if isinstance(exc, UpstreamUnavailableError):
        return _upstream_refusal_outcome(bi, exc)
    if isinstance(exc, LoraNotReadyError):
        return ItemOutcome(
            work_item_id=bi.work_item_id,
            request_id=bi.request_id,
            item_index=bi.item_index,
            disposition="publish_error_and_ack",
            error=str(exc),
            error_code=ErrorCode.LORA_LOADING.value,
            retry_after_s=exc.retry_after_s,
        )
    if isinstance(exc, LoraSelectionError):
        # Every item of the request selects this LoRA, so no one input is at fault.
        message = exc.describe(bi.options) if isinstance(exc, LoraLoadFailedError) else str(exc)
        return _error_outcome(bi, "invalid_request", message)
    if isinstance(exc, InputTooLongError):
        # The input exceeds the model's window: INPUT_TOO_LONG (HTTP 400), as
        # the HTTP path reports it, not a server-side inference failure.
        return _error_outcome(bi, ErrorCode.INPUT_TOO_LONG.value, str(exc))
    if isinstance(exc, (InvalidInputError, msgspec.ValidationError)):
        # A typed-decode failure (decode_item) or a media contract violation;
        # both surface as INVALID_INPUT (HTTP 400), matching the HTTP path.
        return _error_outcome(bi, ErrorCode.INVALID_INPUT.value, str(exc))
    return _error_outcome(bi, _INFERENCE_ERROR_CODE, str(exc))


def _error_outcome(bi: EncodeBatchItem | ScoreBatchItem | ExtractBatchItem, code: str, message: str) -> ItemOutcome:
    return ItemOutcome(
        work_item_id=bi.work_item_id,
        request_id=bi.request_id,
        item_index=bi.item_index,
        disposition="publish_error_and_ack",
        error=message,
        error_code=code,
    )


def _default_nak_delay_s() -> float:
    """NAK delay (seconds) used when a model is evicted / not yet ready.

    Must agree with the worker-sidecar's ``SIE_NAK_DELAY_S`` default so
    redelivery behaviour is consistent across either side choosing the
    fallback.
    """
    return float(os.environ.get("SIE_NAK_DELAY_S", "5.0"))


def _oom_nak_delay_s() -> float:
    """NAK delay (seconds) for retryable OOM / RESOURCE_EXHAUSTED failures.

    This mirrors the deleted Python NATS worker contract: do not publish an
    error and ACK for OOM, because JetStream redelivery may land on a sibling
    worker after memory pressure clears.
    """
    return float(os.environ.get("SIE_OOM_NAK_DELAY_S", "10.0"))
