"""Unit tests for SIEExtractor component."""

from __future__ import annotations

from unittest.mock import NonCallableMagicMock

import numpy as np
import pytest
from sie_haystack import SIEExtractor
from sie_haystack.extractors import Entity
from sie_sdk import RequestError


class TestSIEExtractor:
    """Tests for SIEExtractor component."""

    def test_run_returns_all_types(self, mock_sie_client: object, test_ner_text: str) -> None:
        """Test that run returns all extraction types."""
        extractor = SIEExtractor(
            model="test-extractor",
            labels=["person", "organization", "location"],
        )
        extractor._client = mock_sie_client

        result = extractor.run(text=test_ner_text)

        assert "entities" in result
        assert "relations" in result
        assert "classifications" in result
        assert "objects" in result
        assert isinstance(result["entities"], list)
        assert isinstance(result["relations"], list)
        assert isinstance(result["classifications"], list)
        assert isinstance(result["objects"], list)
        # Mock should return at least some entities
        for entity in result["entities"]:
            assert isinstance(entity, Entity)
            assert entity.text
            assert entity.label
            assert isinstance(entity.score, float)
            assert isinstance(entity.start, int)
            assert isinstance(entity.end, int)

    def test_run_with_custom_labels(self, mock_sie_client: object) -> None:
        """Test extraction with custom labels."""
        custom_labels = ["product", "price", "date"]
        extractor = SIEExtractor(model="test-extractor", labels=custom_labels)
        extractor._client = mock_sie_client

        extractor.run(text="Test text")

        call_kwargs = mock_sie_client.extract.call_args.kwargs
        assert call_kwargs.get("labels") == custom_labels

    def test_run_with_label_override(self, mock_sie_client: object) -> None:
        """Test that per-call labels override configured labels."""
        extractor = SIEExtractor(
            model="test-extractor",
            labels=["person", "organization"],
        )
        extractor._client = mock_sie_client

        override_labels = ["product", "price"]
        extractor.run(text="Test", labels=override_labels)

        call_kwargs = mock_sie_client.extract.call_args.kwargs
        assert call_kwargs.get("labels") == override_labels

    def test_run_passes_entities_for_relation_extraction(self, mock_sie_client: object) -> None:
        """Relation entity spans are forwarded through SIE item metadata."""
        extractor = SIEExtractor(model="jackboyla/glirel-large-v0", labels=["ceo_of"])
        extractor._client = mock_sie_client
        entities = [
            Entity(text="Tim Cook", label="PERSON", score=1.0, start=0, end=8),
            Entity(text="Apple Inc.", label="ORG", score=1.0, start=23, end=33),
        ]

        extractor.run(text="Tim Cook is the CEO of Apple Inc.", entities=entities)

        item = mock_sie_client.extract.call_args.args[1]
        assert item["metadata"] == {
            "entities": [
                {"text": "Tim Cook", "label": "PERSON", "score": 1.0, "start": 0, "end": 8},
                {"text": "Apple Inc.", "label": "ORG", "score": 1.0, "start": 23, "end": 33},
            ]
        }

    def test_custom_model(self, mock_sie_client: object) -> None:
        """Test using a custom model name."""
        extractor = SIEExtractor(model="custom/extraction-model")
        extractor._client = mock_sie_client

        extractor.run(text="Test")

        call_args = mock_sie_client.extract.call_args
        assert call_args[0][0] == "custom/extraction-model"

    def test_default_labels(self, mock_sie_client: object) -> None:
        """Test that default labels are used."""
        extractor = SIEExtractor(model="test-extractor")
        extractor._client = mock_sie_client

        extractor.run(text="Test")

        call_kwargs = mock_sie_client.extract.call_args.kwargs
        # Default labels should be person, organization, location
        assert call_kwargs.get("labels") == ["person", "organization", "location"]

    def test_entity_structure(self, mock_sie_client: object) -> None:
        """Test Entity dataclass structure."""
        entity = Entity(
            text="John Smith",
            label="person",
            score=0.95,
            start=0,
            end=10,
        )

        assert entity.text == "John Smith"
        assert entity.label == "person"
        assert entity.score == 0.95
        assert entity.start == 0
        assert entity.end == 10


def test_run_raises_on_item_error(mock_sie_client: NonCallableMagicMock, extract_item_error: dict[str, str]) -> None:
    mock_sie_client.extract.side_effect = None
    mock_sie_client.extract.return_value = {
        "entities": [],
        "relations": [],
        "classifications": [],
        "objects": [],
        "error": dict(extract_item_error),
    }
    extractor = SIEExtractor(model="test-extractor")
    extractor._client = mock_sie_client

    with pytest.raises(RequestError, match="Extraction failed") as excinfo:
        extractor.run(text="text")

    assert excinfo.value.code == extract_item_error["code"]


@pytest.mark.parametrize("offset", ["5" * 5000, "four", "4", 4.0, True, np.bool_(True)])
@pytest.mark.parametrize("field", ["start", "end"])
def test_an_entity_offset_that_is_not_an_integer_is_a_malformed_response(
    mock_sie_client: NonCallableMagicMock, field: str, offset: object
) -> None:
    entity = {"text": "John", "label": "person", "score": 0.9, "start": 0, "end": 4, field: offset}
    mock_sie_client.extract.side_effect = None
    mock_sie_client.extract.return_value = {
        "entities": [entity],
        "relations": [],
        "classifications": [],
        "objects": [],
    }
    extractor = SIEExtractor(model="test-extractor")
    extractor._client = mock_sie_client

    with pytest.raises(RequestError, match=f"entity {field} is not an integer"):
        extractor.run(text="John")


_SCORED = {
    "entities": ("entity", {"text": "John", "label": "person", "start": 0, "end": 4}),
    "relations": ("relation", {"head": "John", "tail": "Acme", "relation": "works_at"}),
    "classifications": ("classification", {"label": "news"}),
    "objects": ("object", {"label": "cat", "bbox": [0, 0, 1, 1]}),
}
_NOT_SCORES = ["0.9", "nine", "9" * 5000, True, np.bool_(True), float("nan"), float("inf"), 10**400, None]


def _scored_result(field: str, score: object) -> dict[str, object]:
    result: dict[str, object] = {"entities": [], "relations": [], "classifications": [], "objects": []}
    result[field] = [{**_SCORED[field][1], "score": score}]
    return result


@pytest.mark.parametrize("score", _NOT_SCORES)
@pytest.mark.parametrize("field", list(_SCORED))
def test_a_score_that_is_not_a_finite_number_is_a_malformed_response(
    mock_sie_client: NonCallableMagicMock, field: str, score: object
) -> None:
    mock_sie_client.extract.side_effect = None
    mock_sie_client.extract.return_value = _scored_result(field, score)
    extractor = SIEExtractor(model="test-extractor")
    extractor._client = mock_sie_client

    with pytest.raises(RequestError, match=f"{_SCORED[field][0]} score is not a finite number"):
        extractor.run(text="John")


@pytest.mark.parametrize("value", [1, np.int64(1), np.float16(1), np.float32(1)])
@pytest.mark.parametrize("field", list(_SCORED))
def test_a_real_score_reads_as_a_float(mock_sie_client: NonCallableMagicMock, field: str, value: object) -> None:
    mock_sie_client.extract.side_effect = None
    mock_sie_client.extract.return_value = _scored_result(field, value)
    extractor = SIEExtractor(model="test-extractor")
    extractor._client = mock_sie_client

    score = extractor.run(text="John")[field][0].score

    assert (score, type(score)) == (1.0, float)


@pytest.mark.parametrize("value", [np.int64(4), np.uint8(4)])
def test_a_numpy_integer_offset_reads_as_an_int(mock_sie_client: NonCallableMagicMock, value: object) -> None:
    mock_sie_client.extract.side_effect = None
    mock_sie_client.extract.return_value = _scored_result("entities", 0.9)
    mock_sie_client.extract.return_value["entities"][0].update(start=value, end=value)
    extractor = SIEExtractor(model="test-extractor")
    extractor._client = mock_sie_client

    entity = extractor.run(text="John")["entities"][0]

    assert (entity.start, entity.end, type(entity.start)) == (4, 4, int)
