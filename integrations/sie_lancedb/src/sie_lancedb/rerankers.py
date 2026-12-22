"""SIE reranker for LanceDB hybrid search.

Provides a LanceDB-native reranker that uses SIE's score endpoint for
cross-encoder reranking in hybrid (vector + FTS) search pipelines.
"""

from __future__ import annotations

import contextlib
import math
import numbers
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from lancedb.rerankers import Reranker

if TYPE_CHECKING:
    from collections.abc import Mapping

    from sie_sdk import SIEClient


_FLOAT32_MAX = 3.4028234663852886e38  # the largest finite float32


def _finite_score(value: Any) -> float | None:
    """``value`` as a float when it is a non-bool real number that fits a finite float32, else ``None``.

    The bound is the float32 ``_relevance_score`` column's, which stores a larger score as infinity.
    """
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        with contextlib.suppress(OverflowError):
            score = float(value)
            if math.isfinite(score) and abs(score) <= _FLOAT32_MAX:
                return score
    return None


def _scores_by_index(results: Mapping[str, Any], count: int) -> list[float | None]:
    """Map ScoreResult entries back to input positions by item_id.

    Each input is sent with ``id=str(position)``, which the server echoes as
    the entry's ``item_id``. Only an exact echo of a sent id is used: an entry
    whose ``item_id`` is missing, not a string, or not a sent id, or whose
    ``score`` is not a finite float32, is skipped (that row stays
    unscored), so a malformed entry can neither crash the rerank nor mis-assign
    a score to the wrong row.

    Args:
        results: ScoreResult envelope from ``SIEClient.score()``.
        count: Number of input rows.

    Returns:
        Scores indexed by input position (``None`` for any unscored/invalid row).
    """
    positions = {str(index): index for index in range(count)}
    scores: list[float | None] = [None] * count
    for entry in results.get("scores", []):
        item_id = entry.get("item_id")
        score = _finite_score(entry.get("score"))
        if isinstance(item_id, str) and item_id in positions and score is not None:
            scores[positions[item_id]] = score
    return scores


class SIEReranker(Reranker):
    """LanceDB reranker using SIE's cross-encoder scoring.

    Plugs into LanceDB's hybrid search pipeline via the .rerank() method.
    Uses SIEClient.score() to compute relevance scores for query-document
    pairs.

    Example:
        >>> from sie_lancedb import SIEReranker
        >>>
        >>> table.create_fts_index("text")
        >>> results = (
        ...     table.search("flower moon", query_type="hybrid")
        ...     .rerank(SIEReranker(model="jinaai/jina-reranker-v2-base-multilingual"))
        ...     .limit(10)
        ...     .to_list()
        ... )

    Args:
        base_url: URL of the SIE server.
        model: Reranker model name/ID.
        column: Name of the text column to rerank on.
        gpu: Target GPU type for routing (e.g., "l4", "a100-80gb").
        options: Runtime options dict for model adapter overrides.
        timeout_s: Request timeout in seconds.
        return_score: "relevance" (default) returns only _relevance_score,
            "all" also keeps _distance and _score columns.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8080",
        model: str = "jinaai/jina-reranker-v2-base-multilingual",
        column: str = "text",
        gpu: str | None = None,
        options: dict[str, Any] | None = None,
        timeout_s: float = 180.0,
        return_score: str = "relevance",
    ) -> None:
        """Initialize SIE reranker."""
        super().__init__(return_score)
        self._base_url = base_url
        self._model = model
        self._column = column
        self._gpu = gpu
        self._options = options
        self._timeout_s = timeout_s
        self._client: SIEClient | None = None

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

    def rerank_hybrid(
        self,
        query: str,
        vector_results: pa.Table,
        fts_results: pa.Table,
    ) -> pa.Table:
        """Rerank combined vector + FTS results.

        Args:
            query: Search query text.
            vector_results: Results from vector search.
            fts_results: Results from full-text search.

        Returns:
            Merged and reranked table with _relevance_score column.
        """
        combined = self.merge_results(vector_results, fts_results)
        return self._rerank_table(query, combined)

    def rerank_vector(
        self,
        query: str,
        vector_results: pa.Table,
    ) -> pa.Table:
        """Rerank pure vector search results.

        Args:
            query: Search query text.
            vector_results: Results from vector search.

        Returns:
            Reranked table with _relevance_score column.
        """
        return self._rerank_table(query, vector_results)

    def rerank_fts(
        self,
        query: str,
        fts_results: pa.Table,
    ) -> pa.Table:
        """Rerank pure full-text search results.

        Args:
            query: Search query text.
            fts_results: Results from full-text search.

        Returns:
            Reranked table with _relevance_score column.
        """
        return self._rerank_table(query, fts_results)

    def _rerank_table(self, query: str, table: pa.Table) -> pa.Table:
        """Score all rows against the query and add _relevance_score.

        Args:
            query: Search query text.
            table: Table with a text column to score against.

        Returns:
            Table sorted by _relevance_score descending.
        """
        if table.num_rows == 0:
            return self._handle_empty_results(table)

        from sie_sdk.types import Item

        texts = table.column(self._column).to_pylist()
        query_item = Item(text=query)
        doc_items = [Item(text=str(t), id=str(idx)) for idx, t in enumerate(texts)]

        results = self.client.score(self._model, query_item, doc_items)

        scores = _scores_by_index(results, len(texts))

        # Add _relevance_score column and sort. A row the reply left unscored
        # gets a null score, which the descending sort places last.
        table = table.append_column(
            "_relevance_score",
            pa.array(scores, type=pa.float32()),
        )
        table = table.sort_by([("_relevance_score", "descending")])

        if self.score == "relevance":
            table = self._keep_relevance_score(table)

        return table
