"""Unit tests for SIEExtractorTool."""

from __future__ import annotations

from unittest.mock import NonCallableMagicMock

import numpy as np
import pytest
from sie_llamaindex import create_sie_extractor_tool
from sie_llamaindex.extractors import _SIEExtractor
from sie_sdk import RequestError


class TestSIEExtractorTool:
    """Tests for SIE extractor tool."""

    def test_create_extractor_tool(self, mock_sie_client: object) -> None:
        """Test creating extractor tool."""
        tool = create_sie_extractor_tool(
            model="test-extractor",
            labels=["person", "organization"],
        )

        assert tool.metadata.name == "sie_extract"
        assert "person" in tool.metadata.description
        assert "organization" in tool.metadata.description

    def test_extract_entities(self, mock_sie_client: object) -> None:
        """Test extracting entities through the tool."""
        from sie_llamaindex.extractors import _SIEExtractor

        extractor = _SIEExtractor(
            base_url="http://localhost:8080",
            model="test-extractor",
            labels=["person", "organization", "location"],
            options=None,
            gpu=None,
            timeout_s=180.0,
        )
        extractor._client = mock_sie_client

        result = extractor.extract("John Smith works at Acme Corp in New York")

        assert isinstance(result, dict)
        assert "entities" in result
        assert "relations" in result
        assert "classifications" in result
        assert "objects" in result
        # Mock uses probabilistic entity extraction, so result may be empty
        if len(result["entities"]) > 0:
            entity = result["entities"][0]
            assert "text" in entity
            assert "label" in entity
            assert "score" in entity
            assert "start" in entity
            assert "end" in entity

    def test_custom_labels(self, mock_sie_client: object) -> None:
        """Test using custom labels."""
        from sie_llamaindex.extractors import _SIEExtractor

        custom_labels = ["product", "price", "date"]
        extractor = _SIEExtractor(
            base_url="http://localhost:8080",
            model="test-extractor",
            labels=custom_labels,
            options=None,
            gpu=None,
            timeout_s=180.0,
        )
        extractor._client = mock_sie_client

        extractor.extract("test text")

        call_kwargs = mock_sie_client.extract.call_args.kwargs
        assert call_kwargs.get("labels") == custom_labels

    def test_custom_model(self, mock_sie_client: object) -> None:
        """Test using a custom model name."""
        from sie_llamaindex.extractors import _SIEExtractor

        extractor = _SIEExtractor(
            base_url="http://localhost:8080",
            model="custom/extraction-model",
            labels=["person"],
            options=None,
            gpu=None,
            timeout_s=180.0,
        )
        extractor._client = mock_sie_client

        extractor.extract("test")

        call_args = mock_sie_client.extract.call_args
        assert call_args[0][0] == "custom/extraction-model"

    def test_custom_tool_name_and_description(self) -> None:
        """Test custom tool name and description."""
        tool = create_sie_extractor_tool(
            name="my_custom_extractor",
            description="My custom extraction tool",
        )

        assert tool.metadata.name == "my_custom_extractor"
        assert tool.metadata.description == "My custom extraction tool"

    def test_tool_callable(self, mock_sie_client: object) -> None:
        """Test that tool is callable."""
        # Create tool with mocked extractor
        tool = create_sie_extractor_tool(model="test-model")

        # The tool wraps a function that uses _SIEExtractor
        assert callable(tool.fn)


def test_extract_raises_on_item_error(
    mock_sie_client: NonCallableMagicMock, extract_error_text: str, extract_item_error: dict[str, str]
) -> None:
    extractor = _SIEExtractor(
        base_url="http://localhost:8080",
        model="test-extractor",
        labels=["person"],
        options=None,
        gpu=None,
        timeout_s=180.0,
    )
    extractor._client = mock_sie_client

    with pytest.raises(RequestError, match="Extraction failed") as excinfo:
        extractor.extract(extract_error_text)

    assert excinfo.value.code == extract_item_error["code"]


def _extractor_returning(client: NonCallableMagicMock, **offsets: object) -> _SIEExtractor:
    entity = {"text": "John", "label": "person", "score": 0.9, "start": 0, "end": 4, **offsets}
    client.extract.side_effect = None
    client.extract.return_value = {"entities": [entity], "relations": [], "classifications": [], "objects": []}
    extractor = _SIEExtractor(
        base_url="http://localhost:8080",
        model="test-extractor",
        labels=["person"],
        options=None,
        gpu=None,
        timeout_s=180.0,
    )
    extractor._client = client
    return extractor


@pytest.mark.parametrize("offset", ["5" * 5000, "four", "4", 4.0, True, np.bool_(True)])
@pytest.mark.parametrize("field", ["start", "end"])
def test_an_entity_offset_that_is_not_an_integer_is_a_malformed_response(
    mock_sie_client: NonCallableMagicMock, field: str, offset: object
) -> None:
    extractor = _extractor_returning(mock_sie_client, **{field: offset})

    with pytest.raises(RequestError, match=f"entity {field} is not an integer"):
        extractor.extract("John")


def test_an_entity_without_offsets_reads_as_offset_zero(mock_sie_client: NonCallableMagicMock) -> None:
    entity = _extractor_returning(mock_sie_client, start=None, end=None).extract("John")["entities"][0]

    assert (entity["start"], entity["end"]) == (0, 0)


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
    extractor = _extractor_returning(mock_sie_client)
    mock_sie_client.extract.return_value = _scored_result(field, score)

    with pytest.raises(RequestError, match=f"{_SCORED[field][0]} score is not a finite number"):
        extractor.extract("John")


@pytest.mark.parametrize("value", [1, np.int64(1), np.float16(1), np.float32(1)])
@pytest.mark.parametrize("field", list(_SCORED))
def test_a_real_score_reads_as_a_float(mock_sie_client: NonCallableMagicMock, field: str, value: object) -> None:
    extractor = _extractor_returning(mock_sie_client)
    mock_sie_client.extract.return_value = _scored_result(field, value)

    score = extractor.extract("John")[field][0]["score"]

    assert (score, type(score)) == (1.0, float)


@pytest.mark.parametrize("value", [np.int64(4), np.uint8(4)])
def test_a_numpy_integer_offset_reads_as_an_int(mock_sie_client: NonCallableMagicMock, value: object) -> None:
    entity = _extractor_returning(mock_sie_client, start=value, end=value).extract("John")["entities"][0]

    assert (entity["start"], entity["end"], type(entity["start"])) == (4, 4, int)
