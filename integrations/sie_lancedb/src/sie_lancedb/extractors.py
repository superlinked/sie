"""SIE entity extraction for LanceDB table enrichment.

Provides entity extraction that integrates with LanceDB's lakehouse workflows.
Results are stored as lists of Arrow structs. A filter can test the list, for
example its length, or one entity by its position, counted from 1, as in
``entities[1].label = 'person'``, but not all entities at once.

The extractor supports two usage patterns:
1. Direct extraction: extract(texts, labels=...) for manual workflows
2. Table enrichment: enrich_table() for the read-transform-merge pattern
"""

from __future__ import annotations

import contextlib
import math
import numbers
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sie_sdk import RequestError

if TYPE_CHECKING:
    import lancedb
    from sie_sdk import SIEClient

# Arrow struct types for extracted results.
# These are exported so users can reference them in custom schemas.

ENTITY_STRUCT = pa.struct(
    [
        ("text", pa.utf8()),
        ("label", pa.utf8()),
        ("score", pa.float32()),
        ("start", pa.int32()),
        ("end", pa.int32()),
        ("bbox", pa.list_(pa.int32())),
    ]
)
"""Arrow struct for extracted entities.

Fields:
    text: Extracted text span or detected object label.
    label: Entity type (e.g., "person", "organization").
    score: Confidence score.
    start: Character offset start (null for image-based models).
    end: Character offset end (null for image-based models).
    bbox: Bounding box [x, y, w, h] in pixels (null for text-based models).
"""


class SIEExtractor:
    """Entity extraction with LanceDB table enrichment support.

    Wraps SIEClient.extract() to provide entity extraction that integrates
    with LanceDB's read-transform-merge enrichment pattern. Results are
    stored as lists of Arrow structs.

    Example (direct extraction):
        >>> extractor = SIEExtractor(model="urchade/gliner_multi-v2.1")
        >>> entities = extractor.extract(
        ...     ["John Smith works at Apple Inc."],
        ...     labels=["person", "organization"],
        ... )

    Example (table enrichment):
        >>> extractor = SIEExtractor(model="urchade/gliner_multi-v2.1")
        >>> extractor.enrich_table(
        ...     table,
        ...     source_column="text",
        ...     target_column="entities",
        ...     labels=["person", "organization", "location"],
        ...     id_column="id",
        ... )

    Args:
        base_url: URL of the SIE server.
        model: Entity extraction model name/ID.
        gpu: Target GPU type for routing (e.g., "l4", "a100-80gb").
        options: Runtime options dict for model adapter overrides.
        timeout_s: Request timeout in seconds.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8080",
        model: str = "urchade/gliner_multi-v2.1",
        client: SIEClient | None = None,
        gpu: str | None = None,
        options: dict[str, Any] | None = None,
        timeout_s: float = 180.0,
    ) -> None:
        """Initialize SIE extractor."""
        self._base_url = base_url
        self._model = model
        self._gpu = gpu
        self._options = options
        self._timeout_s = timeout_s
        self._client = client

    @property
    def client(self) -> SIEClient:
        """Lazily initialize the SIE client."""
        if self._client is None:
            from sie_sdk import SIEClient

            self._client = SIEClient(
                self._base_url,
                timeout_s=self._timeout_s,
                gpu=self._gpu,
                options=self._options,
            )
        return self._client

    def extract(
        self,
        texts: list[str],
        *,
        labels: list[str],
        batch_size: int = 100,
    ) -> list[list[dict[str, Any]]]:
        """Extract entities from a list of texts.

        Args:
            texts: Texts to extract entities from.
            labels: Entity labels to extract (e.g., ["person", "organization"]).
            batch_size: Number of texts per SIE request.

        Returns:
            List of entity lists, one per input text. Each entity is a dict
            with keys: text, label, score, start, end, bbox.
        """
        if not texts:
            return []

        from sie_sdk.types import Item

        all_entities: list[list[dict[str, Any]]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            items = [Item(text=t) for t in batch]
            results = self.client.extract(self._model, items, labels=labels)

            for offset, result in enumerate(results):
                _raise_for_item_error(result, i + offset)
                entities = result.get("entities", []) if isinstance(result, dict) else getattr(result, "entities", [])
                all_entities.append(_format_entities(entities))

        return all_entities

    def enrich_table(
        self,
        table: lancedb.table.Table,
        *,
        source_column: str,
        target_column: str,
        labels: list[str],
        id_column: str,
        batch_size: int = 100,
    ) -> None:
        """Extract entities from a table column and merge results back.

        Reads the source column, runs entity extraction in batches, and
        adds results as a new Arrow struct column via table.merge().

        The target column type is ``pa.list_(ENTITY_STRUCT)`` where each
        entity has: text, label, score, start, end, bbox.

        Args:
            table: LanceDB table to enrich.
            source_column: Column containing text to extract from.
            target_column: Name for the new entities column.
            labels: Entity labels to extract (e.g., ["person", "organization"]).
            id_column: Column to join on when merging results back.
            batch_size: Number of texts per SIE request.

        Raises:
            ValueError: If the table already has a column named ``target_column``.

        Example:
            >>> extractor = SIEExtractor(model="urchade/gliner_multi-v2.1")
            >>> extractor.enrich_table(
            ...     table,
            ...     source_column="text",
            ...     target_column="entities",
            ...     labels=["person", "organization", "location"],
            ...     id_column="id",
            ... )
            >>> # Table now has an "entities" column:
            >>> table.search("Apple").where("array_length(entities) > 0").to_list()
        """
        if target_column in table.schema.names:
            msg = f"Column '{target_column}' already exists in the table"
            raise ValueError(msg)

        # A merge can only add a column the table does not have yet, so the
        # results of all batches are merged at once.
        enrichment = []
        scanner = table.to_lance().scanner(columns=[source_column, id_column])
        for batch in scanner.to_batches():
            texts = batch.column(source_column).to_pylist()
            entities_per_row = self.extract(texts, labels=labels, batch_size=batch_size)
            enrichment.append(
                pa.table(
                    {
                        id_column: batch.column(id_column),
                        target_column: _build_entities_array(entities_per_row),
                    }
                )
            )
        if enrichment:
            table.merge(pa.concat_tables(enrichment), id_column)


def _raise_for_item_error(result: Any, index: int) -> None:
    """Raise when SIE reports that extraction failed for the item at ``index``."""
    error = result.get("error") if isinstance(result, Mapping) else None
    if isinstance(error, Mapping):
        msg = f"Extraction failed for item {index}: {error.get('message')}"
        raise RequestError(msg, code=error.get("code"), request=result.get("request"))


_INT32 = range(-(2**31), 2**31)
_FLOAT32_MAX = 3.4028234663852886e38  # the largest finite float32


def _int32(value: Any) -> int | None:
    """``value`` as an int when it is an integer other than a bool that fits int32, else ``None``."""
    if isinstance(value, numbers.Integral) and not isinstance(value, bool) and int(value) in _INT32:
        return int(value)
    return None


def _offset(value: Any, name: str) -> int | None:
    """An entity's character offset for the int32 column, ``None`` when it has none."""
    if value is None:
        return None
    offset = _int32(value)
    if offset is None:
        msg = f"Malformed extract response: entity {name} is not a 32-bit integer"
        raise RequestError(msg)
    return offset


def _bbox(value: Any) -> list[int] | None:
    """An entity's bounding box for the int32 list column, ``None`` when it has none.

    A list, a tuple or a one-dimensional array is accepted, as the SDK can decode it as any of them.
    """
    if value is None:
        return None
    coordinates: list[int] = []
    if isinstance(value, list | tuple) or getattr(value, "ndim", None) == 1:
        for item in value:
            coordinate = _int32(item)
            if coordinate is None:
                break
            coordinates.append(coordinate)
        else:
            return coordinates
    msg = "Malformed extract response: entity bbox is not a list of 32-bit integers"
    raise RequestError(msg)


def _score(value: Any) -> float:
    """An entity's score for the float32 column, which it must fit as a finite number."""
    score = math.nan
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        with contextlib.suppress(OverflowError):
            score = float(value)
    if not math.isfinite(score) or abs(score) > _FLOAT32_MAX:
        msg = "Malformed extract response: entity score is not a finite number"
        raise RequestError(msg)
    return score


def _format_entities(entities: list) -> list[dict[str, Any]]:
    """Format raw entity results into normalized dicts.

    Handles both dict and object responses from the SDK.

    Raises:
        RequestError: If an offset or a bbox coordinate does not fit its int32
            column, or a score is not a finite number that fits the float32 column.
    """
    formatted = []
    for e in entities:
        if isinstance(e, dict):
            formatted.append(
                {
                    "text": e.get("text", ""),
                    "label": e.get("label", ""),
                    "score": _score(e.get("score", 0.0)),
                    "start": _offset(e.get("start"), "start"),
                    "end": _offset(e.get("end"), "end"),
                    "bbox": _bbox(e.get("bbox")),
                }
            )
        else:
            formatted.append(
                {
                    "text": getattr(e, "text", ""),
                    "label": getattr(e, "label", ""),
                    "score": _score(getattr(e, "score", 0.0)),
                    "start": _offset(getattr(e, "start", None), "start"),
                    "end": _offset(getattr(e, "end", None), "end"),
                    "bbox": _bbox(getattr(e, "bbox", None)),
                }
            )
    return formatted


def _build_entities_array(
    entities_per_row: list[list[dict[str, Any]]],
) -> pa.Array:
    """Convert entity lists to a PyArrow array of ENTITY_STRUCT lists."""
    return pa.array(entities_per_row, type=pa.list_(ENTITY_STRUCT))
