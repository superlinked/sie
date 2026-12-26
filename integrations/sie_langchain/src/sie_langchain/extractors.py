"""SIE extraction tool for LangChain.

Provides entity, relation, classification, and object extraction using SIE's extract endpoint.
"""

from __future__ import annotations

import contextlib
import math
import numbers
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from langchain_core.callbacks import CallbackManagerForToolRun  # LangChain evaluates the annotations of _run.
from langchain_core.tools import BaseTool
from pydantic import ConfigDict, Field
from sie_sdk import RequestError
from sie_sdk.types import Item

if TYPE_CHECKING:
    from sie_sdk import SIEAsyncClient, SIEClient


def _raise_for_item_error(result: Any) -> None:
    """Raise when SIE reports that extraction failed for this item."""
    error = result.get("error") if isinstance(result, Mapping) else None
    if isinstance(error, Mapping):
        msg = f"Extraction failed: {error.get('message')}"
        raise RequestError(msg, code=error.get("code"), request=result.get("request"))


def _offset(value: Any, name: str) -> int:
    """An entity's character offset, 0 when it has none; any other non-integer is a malformed reply."""
    if value is None:
        return 0
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    msg = f"Malformed extract response: entity {name} is not an integer"
    raise RequestError(msg)


def _score(value: Any, kind: str) -> float:
    """A result's score; one that is not a finite number is a malformed reply."""
    score = math.nan
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        with contextlib.suppress(OverflowError):
            score = float(value)
    if not math.isfinite(score):
        msg = f"Malformed extract response: {kind} score is not a finite number"
        raise RequestError(msg)
    return score


class SIEExtractor(BaseTool):
    """LangChain tool for extraction using SIE.

    Wraps SIEClient.extract() to implement BaseTool for use in agents.
    Returns entities, relations, classifications, and detected objects.

    Example:
        >>> extractor = SIEExtractor(
        ...     base_url="http://localhost:8080",
        ...     model="urchade/gliner_multi-v2.1",
        ...     labels=["person", "organization", "location"],
        ... )
        >>> result = extractor.invoke("John Smith works at Acme Corp in NYC")
        >>> result["entities"]  # list of entity dicts
        >>> result["relations"]  # list of relation dicts

    Args:
        base_url: URL of the SIE server.
        model: Extraction model name/ID.
        labels: Labels to extract (entity types, relation types, or classification labels).
        client: Optional pre-configured SIEClient instance.
        async_client: Optional pre-configured SIEAsyncClient instance.
        options: Runtime options dict for model adapter overrides.
        gpu: Target GPU type for routing (e.g., "l4", "a100-80gb").
        timeout_s: Request timeout in seconds.
    """

    # Pydantic v2 config
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    name: str = "sie_extract"
    description: str = (
        "Extract structured information from text. "
        "Input should be text to analyze. "
        "Returns entities, relations, classifications, and detected objects."
    )

    base_url: str = Field(default="http://localhost:8080")
    model: str = Field(default="urchade/gliner_multi-v2.1")
    labels: list[str] = Field(default_factory=lambda: ["person", "organization", "location"])
    options: dict[str, Any] | None = Field(default=None)
    gpu: str | None = Field(default=None)
    timeout_s: float = Field(default=180.0)

    # Private attributes for clients
    _client: Any = None
    _async_client: Any = None

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8080",
        model: str = "urchade/gliner_multi-v2.1",
        labels: list[str] | None = None,
        client: SIEClient | None = None,
        async_client: SIEAsyncClient | None = None,
        options: dict[str, Any] | None = None,
        gpu: str | None = None,
        timeout_s: float = 180.0,
        **kwargs: Any,
    ) -> None:
        """Initialize SIE extractor."""
        if labels is None:
            labels = ["person", "organization", "location"]
        super().__init__(
            base_url=base_url, model=model, labels=labels, options=options, gpu=gpu, timeout_s=timeout_s, **kwargs
        )
        self._client = client
        self._async_client = async_client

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

    def _run(
        self,
        text: str,
        run_manager: CallbackManagerForToolRun | None = None,  # noqa: ARG002
    ) -> dict[str, list[dict[str, Any]]]:
        """Extract structured information from text.

        Args:
            text: Text to extract from.
            run_manager: Optional callback manager (not used).

        Returns:
            Dict with entities, relations, classifications, and objects lists.
        """
        result = self.client.extract(
            self.model,
            Item(text=text),
            labels=self.labels,
        )

        return self._format_result(result)

    async def _arun(
        self,
        text: str,
        run_manager: CallbackManagerForToolRun | None = None,  # noqa: ARG002
    ) -> dict[str, list[dict[str, Any]]]:
        """Async extract structured information from text.

        Args:
            text: Text to extract from.
            run_manager: Optional callback manager (not used).

        Returns:
            Dict with entities, relations, classifications, and objects lists.
        """
        result = await self.async_client.extract(
            self.model,
            Item(text=text),
            labels=self.labels,
        )

        return self._format_result(result)

    def _format_result(self, result: object) -> dict[str, list[dict[str, Any]]]:
        """Format extraction result into multi-type dict.

        Args:
            result: ExtractResult from SIE.

        Returns:
            Dict with entities, relations, classifications, and objects.

        Raises:
            RequestError: If SIE reports that extraction failed for the text, or the
                reply has an entity offset that is not an integer or a score that is
                not a finite number.
        """
        _raise_for_item_error(result)

        def _get(key: str) -> list:
            if isinstance(result, dict):
                return result.get(key, [])
            return getattr(result, key, [])

        entities = []
        for e in _get("entities"):
            if isinstance(e, dict):
                entities.append(
                    {
                        "text": e.get("text", ""),
                        "label": e.get("label", ""),
                        "score": _score(e.get("score", 0.0), "entity"),
                        "start": _offset(e.get("start"), "start"),
                        "end": _offset(e.get("end"), "end"),
                    }
                )
            else:
                entities.append(
                    {
                        "text": getattr(e, "text", ""),
                        "label": getattr(e, "label", ""),
                        "score": _score(getattr(e, "score", 0.0), "entity"),
                        "start": _offset(getattr(e, "start", None), "start"),
                        "end": _offset(getattr(e, "end", None), "end"),
                    }
                )

        relations = []
        for r in _get("relations"):
            if isinstance(r, dict):
                relations.append(
                    {
                        "head": r.get("head", ""),
                        "tail": r.get("tail", ""),
                        "relation": r.get("relation", ""),
                        "score": _score(r.get("score", 0.0), "relation"),
                    }
                )
            else:
                relations.append(
                    {
                        "head": getattr(r, "head", ""),
                        "tail": getattr(r, "tail", ""),
                        "relation": getattr(r, "relation", ""),
                        "score": _score(getattr(r, "score", 0.0), "relation"),
                    }
                )

        classifications = []
        for c in _get("classifications"):
            if isinstance(c, dict):
                classifications.append(
                    {"label": c.get("label", ""), "score": _score(c.get("score", 0.0), "classification")}
                )
            else:
                classifications.append(
                    {"label": getattr(c, "label", ""), "score": _score(getattr(c, "score", 0.0), "classification")}
                )

        objects = []
        for o in _get("objects"):
            if isinstance(o, dict):
                objects.append(
                    {
                        "label": o.get("label", ""),
                        "score": _score(o.get("score", 0.0), "object"),
                        "bbox": o.get("bbox", []),
                    }
                )
            else:
                objects.append(
                    {
                        "label": getattr(o, "label", ""),
                        "score": _score(getattr(o, "score", 0.0), "object"),
                        "bbox": getattr(o, "bbox", []),
                    }
                )

        return {
            "entities": entities,
            "relations": relations,
            "classifications": classifications,
            "objects": objects,
        }
