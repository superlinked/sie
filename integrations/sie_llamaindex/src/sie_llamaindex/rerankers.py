"""SIE reranker integration for LlamaIndex.

Provides document reranking using SIE's score endpoint.
"""

from __future__ import annotations

import contextlib
import math
import numbers
from typing import TYPE_CHECKING, Any

from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle

if TYPE_CHECKING:
    from collections.abc import Mapping

    from sie_sdk import SIEAsyncClient, SIEClient


def _finite_score(value: Any) -> float | None:
    """``value`` as a float when it is a finite real number other than a bool, else ``None``."""
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        with contextlib.suppress(OverflowError):
            score = float(value)
            if math.isfinite(score):
                return score
    return None


def _scores_by_index(results: Mapping[str, Any], count: int) -> list[float | None]:
    """Map ScoreResult entries back to input positions by item_id.

    Each input is sent with ``id=str(position)``, which the server echoes as
    the entry's ``item_id``. Only an exact echo of a sent id is used: an entry
    whose ``item_id`` is missing, not a string, or not a sent id, or whose
    ``score`` is not a finite number, is skipped (that input stays
    unscored), so a malformed entry can neither crash the rerank nor mis-assign
    a score to the wrong input.

    Args:
        results: ScoreResult envelope from ``SIEClient.score()``.
        count: Number of input items.

    Returns:
        Scores indexed by input position (``None`` for any unscored/invalid item).
    """
    positions = {str(index): index for index in range(count)}
    scores: list[float | None] = [None] * count
    for entry in results.get("scores", []):
        item_id = entry.get("item_id")
        score = _finite_score(entry.get("score"))
        if isinstance(item_id, str) and item_id in positions and score is not None:
            scores[positions[item_id]] = score
    return scores


class SIENodePostprocessor(BaseNodePostprocessor):
    """LlamaIndex node postprocessor using SIE's reranking.

    Wraps SIEClient.score() to implement BaseNodePostprocessor.

    Example:
        >>> from llama_index.core.query_engine import RetrieverQueryEngine
        >>> from sie_llamaindex import SIENodePostprocessor
        >>>
        >>> reranker = SIENodePostprocessor(
        ...     base_url="http://localhost:8080", model="jinaai/jina-reranker-v2-base-multilingual", top_n=3
        ... )
        >>>
        >>> query_engine = RetrieverQueryEngine.from_args(retriever=retriever, node_postprocessors=[reranker])

    Args:
        base_url: URL of the SIE server.
        model: Reranker model name/ID.
        top_n: Number of top nodes to return (default: all).
        options: Runtime options dict for model adapter overrides.
        gpu: Target GPU type for routing (e.g., "l4", "a100-80gb").
        timeout_s: Request timeout in seconds.
    """

    # Pydantic fields
    base_url: str = Field(default="http://localhost:8080", description="SIE server URL")
    model: str = Field(
        default="jinaai/jina-reranker-v2-base-multilingual",
        description="Reranker model name/ID",
    )
    top_n: int | None = Field(default=None, description="Number of top nodes to return")
    options: dict[str, Any] | None = Field(default=None, description="Runtime options")
    gpu: str | None = Field(default=None, description="GPU type for routing")
    timeout_s: float = Field(default=180.0, description="Request timeout")

    # Private attributes for clients
    _client: Any = PrivateAttr(default=None)
    _async_client: Any = PrivateAttr(default=None)

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        model: str = "jinaai/jina-reranker-v2-base-multilingual",
        top_n: int | None = None,
        options: dict[str, Any] | None = None,
        gpu: str | None = None,
        timeout_s: float = 180.0,
        **kwargs: Any,
    ) -> None:
        """Initialize SIE node postprocessor."""
        super().__init__(
            base_url=base_url,
            model=model,
            top_n=top_n,
            options=options,
            gpu=gpu,
            timeout_s=timeout_s,
            **kwargs,
        )
        self._client = None
        self._async_client = None

    @classmethod
    def class_name(cls) -> str:
        """Return class name for serialization."""
        return "SIENodePostprocessor"

    @property
    def client(self) -> SIEClient:
        """Get or create the sync SIEClient."""
        if self._client is None:
            from sie_sdk import SIEClient

            self._client = SIEClient(
                self.base_url,
                timeout_s=self.timeout_s,
                gpu=self.gpu,
                options=self.options,
            )
        return self._client

    @property
    def async_client(self) -> SIEAsyncClient:
        """Get or create the async SIEClient."""
        if self._async_client is None:
            from sie_sdk import SIEAsyncClient

            self._async_client = SIEAsyncClient(
                self.base_url,
                timeout_s=self.timeout_s,
                gpu=self.gpu,
                options=self.options,
            )
        return self._async_client

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> list[NodeWithScore]:
        """Rerank nodes by relevance to query.

        Args:
            nodes: List of nodes with scores to rerank.
            query_bundle: Query bundle containing query string.

        Returns:
            Reranked nodes with updated scores.
        """
        if not nodes:
            return []

        if query_bundle is None:
            # No query to rerank against, return as-is
            return nodes

        from sie_sdk.types import Item

        query_text = query_bundle.query_str
        query_item = Item(text=query_text)
        doc_items = [Item(text=node.node.get_content(), id=str(idx)) for idx, node in enumerate(nodes)]

        results = self.client.score(
            self.model,
            query_item,
            doc_items,
        )

        # Build reranked nodes
        reranked = self._build_reranked_nodes(nodes, results)

        # Apply top_n limit if specified
        if self.top_n is not None:
            return reranked[: self.top_n]
        return reranked

    def _build_reranked_nodes(
        self,
        nodes: list[NodeWithScore],
        results: Mapping[str, Any],
    ) -> list[NodeWithScore]:
        """Build reranked nodes from score results.

        Args:
            nodes: Original nodes.
            results: ScoreResult envelope from ``SIEClient.score()``. Ranked
                entries live under ``results["scores"]`` (each a ScoreEntry whose
                ``item_id`` echoes the input position sent as the item ``id``,
                plus ``score``), already sorted by relevance descending. The
                envelope also exposes ``results["request"]`` (request id) and
                ``results["usage"]`` (token usage); those are available but
                intentionally not plumbed through the LlamaIndex contract.

        Returns:
            Reranked nodes (relevance descending) with new scores. A node the
            reply left unscored is dropped rather than given a score.
        """
        scores = _scores_by_index(results, len(nodes))
        scored = [(score, node) for score, node in zip(scores, nodes, strict=True) if score is not None]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [NodeWithScore(node=node.node, score=score) for score, node in scored]
