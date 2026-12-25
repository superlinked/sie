"""Pure helpers for the jobs surface (``client.jobs``) — no transport.

The jobs API is the gateway's batch class. ``client.jobs.submit(...)`` binds
to ``POST /v1/jobs``; this module owns the transport-free pieces so they stay
unit-testable without a gateway:

* :func:`build_job_body` — the ``source → operation → sink / when`` slot
  mapping onto the ``POST /v1/jobs`` body (inline items).
* :func:`decode_result_item` / :func:`job_chunks` — decode a finished job's
  msgpack chunk refs into per-item results (results are refs, not payloads).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from sie_sdk._msgpack import unpackb as unpack_msgpack
from sie_sdk.types import JobChunk, JobItemErrorDetail, JobResultItem, parse_credits_decimal

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Job states with no further transitions (job lifecycle).
TERMINAL_JOB_STATES = frozenset({"succeeded", "failed", "suspended", "cancelled"})

# Sink sentinels: return the results (default).
_SINK_RETURN = frozenset({"return", "default"})


def _norm_item(item: Any, index: int) -> dict[str, Any]:
    """Normalize a job item to the ``/v1/encode`` item contract (``{text}``/``{id,text}``)."""
    if isinstance(item, str):
        return {"text": item}
    if isinstance(item, dict):
        return item
    msg = f"item {index} must be a string or an object, got {type(item).__name__}"
    raise ValueError(msg)


def _resolve_source(source: Any) -> list[dict[str, Any]]:
    """Map the ``source`` slot onto inline job items."""
    if isinstance(source, list):
        if not source:
            msg = "inline source has no items"
            raise ValueError(msg)
        return [_norm_item(item, i) for i, item in enumerate(source)]
    # A bare URI is refused, never sent as text: it names data the job would not read.
    if isinstance(source, str) and source.strip() and "://" not in source:
        # A bare string is one inline text item (the "embed this text" case).
        return [{"text": source}]
    msg = "source must be inline items (a list or a text string), not a URI; pass text that contains '://' in a list"
    raise ValueError(msg)


def _check_sink(sink: Any) -> None:
    """Accept the only sink of an inline job: results return to the caller."""
    if sink is None or (isinstance(sink, str) and sink.strip().lower() in _SINK_RETURN):
        return
    msg = "sink must be omitted or 'return'; a job's results are read with jobs.results()"
    raise ValueError(msg)


def _resolve_when(when: Any) -> dict[str, Any]:
    """Accept the only trigger implemented by the strict public jobs schema."""
    if when is None or (isinstance(when, str) and when.strip().lower() in {"", "now"}):
        return {}
    msg = f"scheduled and watched jobs are not available; omit when or use 'now', got {when!r}"
    raise ValueError(msg)


def build_job_body(
    *,
    source: Any,
    operation: str,
    model: str,
    sink: Any = None,
    when: Any = None,
    output_types: Sequence[str] | None = None,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compose the ``POST /v1/jobs`` body from the source/op/sink/when slots.

    A thin, pure mapping onto inline ``items``. A bare string ``source`` that
    contains ``://`` is refused; pass such text in a list. ``options`` is one opaque
    job-level operation map, applied uniformly to every item (operation matrix:
    score → ``options.query``, extract → ``options.labels`` /
    ``options.output_schema``, generate → sampling such as ``max_new_tokens``);
    it is forwarded as-is. Only the fields that are set ride the wire.

    Raises:
        ValueError: If the source/sink/when/options slots cannot be resolved.
    """
    body: dict[str, Any] = {"operation": operation, "model": model, "items": _resolve_source(source)}
    _check_sink(sink)
    body.update(_resolve_when(when))
    if output_types:
        body["output_types"] = list(output_types)
    if options is not None:
        if not isinstance(options, Mapping):
            msg = f"options must be a mapping (one job-level operation map), got {type(options).__name__}"
            raise ValueError(msg)
        if options:
            body["options"] = dict(options)
    return body


def _to_array(value: Any) -> NDArray[Any] | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (list, tuple)):
        return np.asarray(value)
    if hasattr(value, "tolist"):
        return np.asarray(value)
    return None


def _dense_info(dense: Any) -> tuple[int | None, NDArray[Any] | None]:
    """Extract (dims, vector) from a decoded dense embedding of unknown shape.

    The vector may be a numpy array (msgpack-numpy) or a plain list, so keys are
    probed with explicit ``is None`` checks — ``a or b`` on an ndarray raises.
    """
    if dense is None:
        return None, None
    if isinstance(dense, dict):
        raw: Any = None
        for candidate in ("values", "vector", "dense"):
            if dense.get(candidate) is not None:
                raw = dense.get(candidate)
                break
        vector = _to_array(raw)
        dims = dense.get("dims")
        if dims is None and vector is not None:
            dims = int(vector.shape[0])
        return dims, vector
    vector = _to_array(dense)
    return (int(vector.shape[0]) if vector is not None else None), vector


def _result_item_error(result: Mapping[str, Any]) -> JobItemErrorDetail | None:
    """Extract a per-item failure from a ``WorkResult`` map (``error``/``error_code``).

    The gateway writes every item's ``WorkResult`` into the chunk ref — including
    failures, each carrying its own ``error`` (free text) and ``error_code`` — so
    a caller can see WHY a specific item failed. Returns ``None`` when the item
    reports no failure signal (a success, or a bare-count chunk error with no
    per-item detail).
    """
    code = result.get("error_code")
    message = result.get("error")
    if code is None and message is None:
        return None
    detail: JobItemErrorDetail = {}
    if code is not None:
        detail["code"] = code
    if message is not None:
        detail["message"] = message
    return detail


def decode_result_item(result: Any) -> JobResultItem:
    """Decode one WorkResult map (from a chunk ref) into a per-item result.

    The chunk's ``result_msgpack`` bytes carry the same wire shape the realtime
    path returns per item. ``result`` holds it whole, for every operation; a dense
    vector is also given as ``dense``, a numpy array (SDK-native, like
    :meth:`SIEClient.encode`). A failed item carries no ``result_msgpack``
    but does carry ``success=False`` plus an ``error``/``error_code`` pair, which
    surfaces as :data:`JobResultItem.error`.
    """
    payload = result.get("result_msgpack") if isinstance(result, dict) else None
    decoded: Any = None
    if isinstance(payload, (bytes, bytearray)):
        try:
            decoded = unpack_msgpack(bytes(payload), numeric_arrays=True)
        except Exception:  # noqa: BLE001 - a malformed payload should not abort retrieval
            decoded = None
    dense = decoded.get("dense") if isinstance(decoded, dict) else None
    dims, vector = _dense_info(dense)
    if isinstance(result, dict):
        # The wire id is ``work_item_id``; older/inline results use ``id``. The
        # bare-count chunk error names no ids, so a per-item id comes only from
        # the item's own WorkResult (never fabricated). Fall back on an explicit
        # ``is None`` check, not ``or``: a falsy-but-valid id (integer ``0`` or an
        # empty string) is a real id and must be preserved, not replaced.
        item_id = result.get("id")
        if item_id is None:
            item_id = result.get("work_item_id")
    else:
        item_id = None
    item: JobResultItem = {
        "id": item_id,
        "success": result.get("success") if isinstance(result, dict) else None,
        "units": result.get("units") if isinstance(result, dict) else None,
        "dims": dims,
        "dense": vector,
        "result": decoded,
    }
    error = _result_item_error(result) if isinstance(result, dict) else None
    if error is not None:
        item["error"] = error
    return item


def job_chunks(job_doc: Mapping[str, Any]) -> list[JobChunk]:
    """The chunk-ref metadata from a job status doc (``output.chunks`` refs)."""
    raw = (job_doc.get("output") or {}).get("chunks") or []
    return [
        {
            "seq": chunk.get("seq"),
            "items": chunk.get("items"),
            "state": chunk.get("state"),
            "ref": chunk.get("ref"),
            "units": chunk.get("units"),
            "credits_charged": chunk.get("credits_charged"),
            "credits_charged_decimal": parse_credits_decimal(chunk.get("credits_charged_decimal")),
            "rate_book_version": chunk.get("rate_book_version"),
            "error": chunk.get("error"),
        }
        for chunk in raw
    ]


class MalformedChunkError(Exception):
    """A chunk ref's bytes could not be decoded as a msgpack ``WorkResult`` array.

    Distinct from a chunk that published no ref at all: the bytes exist but are
    garbage (not msgpack, or not a list). That is a DECODE fault, not evidence of
    failed publication or billing, so the caller flags it separately and never
    conflates it with a genuinely-unpublished, already-billed chunk.
    """


def decode_chunk_bytes(raw: bytes) -> list[JobResultItem]:
    """Decode a chunk ref's msgpack ``WorkResult`` array into per-item results.

    Raises:
        MalformedChunkError: If the ref's bytes are not decodable msgpack or do
            not decode to a list. The caller confines this (one bad chunk cannot
            sink the whole ``jobs.results()`` call) and reports it as a decode
            fault, distinct from an unpublished chunk. Per-item decoding stays
            defensive (see :func:`decode_result_item`).
    """
    try:
        results = unpack_msgpack(raw, numeric_arrays=False)
    except Exception as exc:
        # Normalize any decode failure (FormatError, ExtraData, ...) to one signal.
        msg = "chunk ref bytes are not decodable msgpack"
        raise MalformedChunkError(msg) from exc
    if not isinstance(results, list):
        msg = f"chunk ref decoded to {type(results).__name__}, not a WorkResult list"
        raise MalformedChunkError(msg)
    return [decode_result_item(r) for r in results]
