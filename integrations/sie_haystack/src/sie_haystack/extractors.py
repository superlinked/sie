"""SIE extractor component for Haystack.

Provides SIEExtractor for extracting entities, relations, classifications,
and detected objects from text.
"""

import contextlib
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional, Union

from haystack import component
from sie_sdk import RequestError
from sie_sdk.types import Item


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


@dataclass
class Entity:
    """Extracted entity with position and label information."""

    text: str
    label: str
    score: float
    start: int
    end: int


@dataclass
class Relation:
    """Extracted relation triple between two entities."""

    head: str
    tail: str
    relation: str
    score: float


@dataclass
class Classification:
    """Text classification result."""

    label: str
    score: float


@dataclass
class DetectedObject:
    """Detected object with bounding box."""

    label: str
    score: float
    bbox: list[int]


@component
class SIEExtractor:
    """Extracts structured information from text using SIE.

    Use this component to extract named entities, relations, classifications,
    and detected objects using GLiNER, GLiREL, GLiClass, or similar models.

    Example:
        >>> extractor = SIEExtractor(
        ...     base_url="http://localhost:8080",
        ...     model="urchade/gliner_multi-v2.1",
        ...     labels=["person", "organization", "location"],
        ... )
        >>> result = extractor.run(text="John Smith works at Google in New York.")
        >>> entities = result["entities"]
        >>> for entity in entities:
        ...     print(f"{entity.text} ({entity.label}): {entity.score:.2f}")
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        model: str = "urchade/gliner_multi-v2.1",
        labels: list[str] | None = None,
        *,
        gpu: str | None = None,
        options: dict[str, Any] | None = None,
        timeout_s: float = 180.0,
    ) -> None:
        """Initialize the extractor.

        Args:
            base_url: URL of the SIE server.
            model: Model name to use for extraction.
            labels: Labels to extract (entity types, relation types, or classification labels).
            gpu: GPU type to use (e.g., "l4", "a100"). Passed to SDK as default.
            options: Model-specific options. Passed to SDK as default.
            timeout_s: Request timeout in seconds.
        """
        self.base_url = base_url
        self.model = model
        self.labels = labels or ["person", "organization", "location"]
        self.gpu = gpu
        self.options = options
        self.timeout_s = timeout_s
        self._client: Any = None

    @property
    def client(self) -> Any:
        """Lazily initialize the SIE client."""
        if self._client is None:
            from sie_sdk import SIEClient

            self._client = SIEClient(
                self.base_url,
                timeout_s=self.timeout_s,
                gpu=self.gpu,
                options=self.options,
            )
        return self._client

    def warm_up(self) -> None:
        """Warm up the component by initializing the client."""
        _ = self.client

    @component.output_types(
        entities=list[Entity],
        relations=list[Relation],
        classifications=list[Classification],
        objects=list[DetectedObject],
    )
    def run(
        self,
        text: str,
        # Haystack before 2.17 connects nothing to ``list[...] | None``.
        labels: Optional[list[str]] = None,  # noqa: UP045
        entities: Optional[list[Union[Entity, dict[str, Any]]]] = None,  # noqa: UP007, UP045
    ) -> dict[str, list]:
        """Extract structured information from text.

        Args:
            text: The text to extract from.
            labels: Override the configured labels for this call.
            entities: Entity spans for relation extraction models such as GLiREL.
                Each span uses character offsets with an exclusive ``end``.

        Returns:
            Dictionary with entities, relations, classifications, and objects.
        """
        effective_labels = labels if labels is not None else self.labels
        metadata = None
        if entities is not None:
            metadata = {
                "entities": [
                    dict(entity)
                    if isinstance(entity, dict)
                    else {
                        "text": entity.text,
                        "label": entity.label,
                        "score": entity.score,
                        "start": entity.start,
                        "end": entity.end,
                    }
                    for entity in entities
                ]
            }

        result = self.client.extract(
            self.model,
            Item(text=text, metadata=metadata),
            labels=effective_labels,
        )
        _raise_for_item_error(result)

        return {
            "entities": self._build_entities(result),
            "relations": self._build_relations(result),
            "classifications": self._build_classifications(result),
            "objects": self._build_objects(result),
        }

    def _build_entities(self, result: Any) -> list[Entity]:
        """Build Entity objects from SDK result."""
        items = self._get_field(result, "entities")
        entities = []
        for item in items:
            if isinstance(item, dict):
                entities.append(
                    Entity(
                        text=item.get("text", ""),
                        label=item.get("label", ""),
                        score=_score(item.get("score", 0.0), "entity"),
                        start=_offset(item.get("start"), "start"),
                        end=_offset(item.get("end"), "end"),
                    )
                )
            else:
                entities.append(
                    Entity(
                        text=getattr(item, "text", ""),
                        label=getattr(item, "label", ""),
                        score=_score(getattr(item, "score", 0.0), "entity"),
                        start=_offset(getattr(item, "start", None), "start"),
                        end=_offset(getattr(item, "end", None), "end"),
                    )
                )
        return entities

    def _build_relations(self, result: Any) -> list[Relation]:
        """Build Relation objects from SDK result."""
        items = self._get_field(result, "relations")
        relations = []
        for item in items:
            if isinstance(item, dict):
                relations.append(
                    Relation(
                        head=item.get("head", ""),
                        tail=item.get("tail", ""),
                        relation=item.get("relation", ""),
                        score=_score(item.get("score", 0.0), "relation"),
                    )
                )
            else:
                relations.append(
                    Relation(
                        head=getattr(item, "head", ""),
                        tail=getattr(item, "tail", ""),
                        relation=getattr(item, "relation", ""),
                        score=_score(getattr(item, "score", 0.0), "relation"),
                    )
                )
        return relations

    def _build_classifications(self, result: Any) -> list[Classification]:
        """Build Classification objects from SDK result."""
        items = self._get_field(result, "classifications")
        classifications = []
        for item in items:
            if isinstance(item, dict):
                classifications.append(
                    Classification(
                        label=item.get("label", ""),
                        score=_score(item.get("score", 0.0), "classification"),
                    )
                )
            else:
                classifications.append(
                    Classification(
                        label=getattr(item, "label", ""),
                        score=_score(getattr(item, "score", 0.0), "classification"),
                    )
                )
        return classifications

    def _build_objects(self, result: Any) -> list[DetectedObject]:
        """Build DetectedObject objects from SDK result."""
        items = self._get_field(result, "objects")
        objects = []
        for item in items:
            if isinstance(item, dict):
                objects.append(
                    DetectedObject(
                        label=item.get("label", ""),
                        score=_score(item.get("score", 0.0), "object"),
                        bbox=item.get("bbox", []),
                    )
                )
            else:
                objects.append(
                    DetectedObject(
                        label=getattr(item, "label", ""),
                        score=_score(getattr(item, "score", 0.0), "object"),
                        bbox=getattr(item, "bbox", []),
                    )
                )
        return objects

    def _get_field(self, result: Any, field: str) -> list:
        """Extract a field from the SDK result."""
        if isinstance(result, dict):
            return result.get(field, [])
        return getattr(result, field, [])
