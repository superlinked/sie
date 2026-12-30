"""Unit tests for SIEExtractor."""

from __future__ import annotations

from unittest.mock import NonCallableMagicMock

import numpy as np
import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from sie_langchain import SIEExtractor
from sie_sdk import RequestError


class TestSIEExtractor:
    """Tests for SIEExtractor class."""

    def test_extract_returns_multi_type_dict(self, mock_sie_client: object, test_ner_text: str) -> None:
        """Test extracting returns dict with all extraction types."""
        extractor = SIEExtractor(
            client=mock_sie_client, model="test-ner", labels=["PERSON", "ORGANIZATION", "LOCATION"]
        )

        result = extractor._run(test_ner_text)

        assert isinstance(result, dict)
        assert "entities" in result
        assert "relations" in result
        assert "classifications" in result
        assert "objects" in result
        assert isinstance(result["entities"], list)
        assert isinstance(result["relations"], list)
        assert isinstance(result["classifications"], list)
        assert isinstance(result["objects"], list)
        # Mock may or may not return entities based on random seed
        for entity in result["entities"]:
            assert "text" in entity
            assert "label" in entity
            assert "score" in entity
            assert "start" in entity
            assert "end" in entity

    def test_extract_invoke(self, mock_sie_client: object, test_ner_text: str) -> None:
        """Test extracting via invoke interface."""
        extractor = SIEExtractor(client=mock_sie_client, model="test-ner", labels=["PERSON", "ORGANIZATION"])

        result = extractor.invoke(test_ner_text)

        assert isinstance(result, dict)
        assert "entities" in result

    def test_an_agent_can_offer_and_call_the_tool(self, mock_sie_client: object, test_ner_text: str) -> None:
        extractor = SIEExtractor(client=mock_sie_client, model="test-ner", labels=["PERSON", "ORGANIZATION"])

        function = convert_to_openai_tool(extractor)["function"]
        call = {"name": function["name"], "args": {"text": test_ner_text}, "id": "1", "type": "tool_call"}

        assert list(function["parameters"]["properties"]) == ["text"]
        assert '"entities"' in extractor.invoke(call).content
        assert mock_sie_client.extract.call_args.args[1]["text"] == test_ner_text

    def test_custom_labels(self, mock_sie_client: object) -> None:
        """Test using custom entity labels."""
        custom_labels = ["PRODUCT", "PRICE", "DATE"]
        extractor = SIEExtractor(client=mock_sie_client, model="test-ner", labels=custom_labels)

        assert extractor.labels == custom_labels

    def test_custom_model(self, mock_sie_client: object) -> None:
        """Test using a custom model name."""
        extractor = SIEExtractor(client=mock_sie_client, model="custom/ner-model")

        extractor._run("test text")

        mock_sie_client.extract.assert_called()
        call_args = mock_sie_client.extract.call_args
        assert call_args[0][0] == "custom/ner-model"

    def test_tool_name_and_description(self) -> None:
        """Test tool has proper name and description."""
        extractor = SIEExtractor()

        assert extractor.name == "sie_extract"
        assert "extract" in extractor.description.lower()


class TestSIEExtractorAsync:
    """Tests for async SIEExtractor methods."""

    @pytest.mark.asyncio
    async def test_aextract(self, mock_sie_async_client: object, test_ner_text: str) -> None:
        """Test async extracting."""
        extractor = SIEExtractor(
            async_client=mock_sie_async_client, model="test-ner", labels=["PERSON", "ORGANIZATION"]
        )

        result = await extractor._arun(test_ner_text)

        assert isinstance(result, dict)
        assert "entities" in result
        assert "relations" in result

    @pytest.mark.asyncio
    async def test_aextract_invoke(self, mock_sie_async_client: object, test_ner_text: str) -> None:
        """Test async extracting via ainvoke."""
        extractor = SIEExtractor(async_client=mock_sie_async_client, model="test-ner")

        result = await extractor.ainvoke(test_ner_text)

        assert isinstance(result, dict)


def test_extract_raises_on_item_error(
    mock_sie_client: NonCallableMagicMock, extract_error_text: str, extract_item_error: dict[str, str]
) -> None:
    extractor = SIEExtractor(client=mock_sie_client, model="test-ner", labels=["PERSON"])

    with pytest.raises(RequestError, match="Extraction failed") as excinfo:
        extractor._run(extract_error_text)

    assert excinfo.value.code == extract_item_error["code"]


@pytest.mark.asyncio
async def test_aextract_raises_on_item_error(
    mock_sie_async_client: NonCallableMagicMock, extract_error_text: str, extract_item_error: dict[str, str]
) -> None:
    extractor = SIEExtractor(async_client=mock_sie_async_client, model="test-ner", labels=["PERSON"])

    with pytest.raises(RequestError, match="Extraction failed") as excinfo:
        await extractor._arun(extract_error_text)

    assert excinfo.value.code == extract_item_error["code"]


def _entity_result(**offsets: object) -> dict[str, object]:
    entity = {"text": "John", "label": "person", "score": 0.9, "start": 0, "end": 4, **offsets}
    return {"entities": [entity], "relations": [], "classifications": [], "objects": []}


@pytest.mark.parametrize("offset", ["5" * 5000, "four", "4", 4.0, True, np.bool_(True)])
@pytest.mark.parametrize("field", ["start", "end"])
def test_an_entity_offset_that_is_not_an_integer_is_a_malformed_response(
    mock_sie_client: NonCallableMagicMock, field: str, offset: object
) -> None:
    mock_sie_client.extract.side_effect = None
    mock_sie_client.extract.return_value = _entity_result(**{field: offset})
    extractor = SIEExtractor(client=mock_sie_client, model="test-ner", labels=["PERSON"])

    with pytest.raises(RequestError, match=f"entity {field} is not an integer"):
        extractor._run("John")


def test_an_entity_without_offsets_reads_as_offset_zero(mock_sie_client: NonCallableMagicMock) -> None:
    mock_sie_client.extract.side_effect = None
    mock_sie_client.extract.return_value = _entity_result(start=None, end=None)
    extractor = SIEExtractor(client=mock_sie_client, model="test-ner", labels=["PERSON"])

    entity = extractor._run("John")["entities"][0]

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
    mock_sie_client.extract.side_effect = None
    mock_sie_client.extract.return_value = _scored_result(field, score)
    extractor = SIEExtractor(client=mock_sie_client, model="test-ner", labels=["PERSON"])

    with pytest.raises(RequestError, match=f"{_SCORED[field][0]} score is not a finite number"):
        extractor._run("John")


@pytest.mark.parametrize("value", [1, np.int64(1), np.float16(1), np.float32(1)])
@pytest.mark.parametrize("field", list(_SCORED))
def test_a_real_score_reads_as_a_float(mock_sie_client: NonCallableMagicMock, field: str, value: object) -> None:
    mock_sie_client.extract.side_effect = None
    mock_sie_client.extract.return_value = _scored_result(field, value)
    extractor = SIEExtractor(client=mock_sie_client, model="test-ner", labels=["PERSON"])

    score = extractor._run("John")[field][0]["score"]

    assert (score, type(score)) == (1.0, float)


@pytest.mark.parametrize("value", [np.int64(4), np.uint8(4)])
def test_a_numpy_integer_offset_reads_as_an_int(mock_sie_client: NonCallableMagicMock, value: object) -> None:
    mock_sie_client.extract.side_effect = None
    mock_sie_client.extract.return_value = _entity_result(start=value, end=value)
    extractor = SIEExtractor(client=mock_sie_client, model="test-ner", labels=["PERSON"])

    entity = extractor._run("John")["entities"][0]

    assert (entity["start"], entity["end"], type(entity["start"])) == (4, 4, int)
