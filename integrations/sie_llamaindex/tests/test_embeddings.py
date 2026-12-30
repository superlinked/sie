"""Unit tests for SIEEmbedding, SIEMultiModalEmbedding, and SIESparseEmbeddingFunction."""

from __future__ import annotations

from io import BytesIO

import pytest
from llama_index.core.bridge.pydantic import ConfigDict, Field
from pydantic import AliasChoices, AliasPath, computed_field
from sie_llamaindex import SIEEmbedding, SIEMultiModalEmbedding, SIESparseEmbeddingFunction


@pytest.mark.parametrize("cls", [SIEEmbedding, SIEMultiModalEmbedding])
class TestUnknownArguments:
    """The base class drops unknown arguments, so ``model=`` would silently select the default model."""

    def test_unknown_argument_is_refused(self, cls: type[SIEEmbedding | SIEMultiModalEmbedding]) -> None:
        with pytest.raises(TypeError, match=f"{cls.__name__} got unexpected arguments: api_key, model$"):
            cls(model="my/model", api_key="key", class_name=cls.class_name())

    def test_base_class_arguments_and_saved_settings_still_load(
        self, cls: type[SIEEmbedding | SIEMultiModalEmbedding]
    ) -> None:
        embedding = cls(model_name="my/model", num_workers=2)
        saved = embedding.model_dump()

        assert embedding.num_workers == 2
        assert saved["class_name"] == cls.class_name()
        for loaded in (
            cls(**saved),
            cls.model_validate(saved),
            cls.model_validate_json(embedding.model_dump_json()),
            cls.from_dict(embedding.to_dict()),
            cls.from_json(embedding.to_json()),
            cls.from_dict({**saved, "field_of_a_newer_version": None}),
        ):
            assert loaded.model_dump() == saved

    def test_subclass_decides_which_arguments_it_knows(self, cls: type[SIEEmbedding | SIEMultiModalEmbedding]) -> None:
        class WithAlias(cls):
            tag: str = Field(default="", alias="myTag")
            color: str = Field(default="", validation_alias=AliasChoices("myColor", AliasPath("look", "color")))

        class WithExtraFields(cls):
            model_config = ConfigDict(extra="allow")

        class WithIgnoredFields(cls):
            model_config = ConfigDict(extra="ignore")

        assert WithAlias(myTag="a").tag == "a"
        assert WithAlias(myColor="red").color == "red"
        assert WithAlias(look={"color": "red"}).color == "red"
        assert WithExtraFields(note="b").note == "b"
        assert "note" not in WithIgnoredFields(note="b").model_dump()

    def test_subclass_with_a_computed_field_loads_its_saved_settings(
        self, cls: type[SIEEmbedding | SIEMultiModalEmbedding]
    ) -> None:
        class WithComputedField(cls):
            @computed_field
            @property
            def label(self) -> str:
                return f"SIE {self.model_name}"

        saved = WithComputedField(model_name="my/model").model_dump()

        assert saved["label"] == "SIE my/model"
        assert WithComputedField(**saved).model_dump() == saved


class TestSIEEmbedding:
    """Tests for SIEEmbedding class."""

    def test_get_text_embedding(self, mock_sie_client: object) -> None:
        """Test getting embedding for a single text."""
        embedding = SIEEmbedding(model_name="test-model")
        embedding._client = mock_sie_client

        result = embedding._get_text_embedding("Hello world")

        assert len(result) == 384  # Mock returns 384-dim
        assert all(isinstance(x, float) for x in result)

    def test_get_text_embeddings_batch(self, mock_sie_client: object) -> None:
        """Test getting embeddings for multiple texts."""
        embedding = SIEEmbedding(model_name="test-model")
        embedding._client = mock_sie_client

        texts = ["Hello", "World", "Test"]
        results = embedding._get_text_embeddings(texts)

        assert len(results) == 3
        for result in results:
            assert len(result) == 384

    def test_get_text_embeddings_empty(self, mock_sie_client: object) -> None:
        """Test getting embeddings for empty list."""
        embedding = SIEEmbedding(model_name="test-model")
        embedding._client = mock_sie_client

        results = embedding._get_text_embeddings([])

        assert results == []

    def test_get_query_embedding(self, mock_sie_client: object) -> None:
        """Test getting query embedding."""
        embedding = SIEEmbedding(model_name="test-model")
        embedding._client = mock_sie_client

        result = embedding._get_query_embedding("What is the meaning of life?")

        assert len(result) == 384
        mock_sie_client.encode.assert_called()
        # Verify is_query=True was passed in options
        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("options", {}).get("is_query") is True

    def test_custom_model_name(self, mock_sie_client: object) -> None:
        """Test using a custom model name."""
        embedding = SIEEmbedding(model_name="custom/embedding-model")
        embedding._client = mock_sie_client

        embedding._get_text_embedding("test")

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "custom/embedding-model"

    def test_custom_instruction(self, mock_sie_client: object) -> None:
        """Test passing custom instruction."""
        embedding = SIEEmbedding(
            model_name="test-model",
            instruction="Represent this for search:",
        )
        embedding._client = mock_sie_client

        embedding._get_text_embedding("test")

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("instruction") == "Represent this for search:"

    def test_class_name(self) -> None:
        """Test class_name returns correct identifier."""
        assert SIEEmbedding.class_name() == "SIEEmbedding"


class TestSIEMultiModalEmbedding:
    """Tests for SIEMultiModalEmbedding class."""

    def test_get_image_embedding(self, mock_sie_client: object, test_image_paths: list[str]) -> None:
        """Test getting embedding for a single image."""
        embedding = SIEMultiModalEmbedding(model_name="openai/clip-vit-large-patch14")
        embedding._client = mock_sie_client

        result = embedding._get_image_embedding(test_image_paths[0])

        assert len(result) == 384
        assert all(isinstance(x, float) for x in result)

    def test_get_image_embeddings_batch(self, mock_sie_client: object, test_image_paths: list[str]) -> None:
        """Test getting embeddings for multiple images."""
        embedding = SIEMultiModalEmbedding(model_name="openai/clip-vit-large-patch14")
        embedding._client = mock_sie_client

        results = embedding._get_image_embeddings(test_image_paths)

        assert len(results) == 2
        for result in results:
            assert len(result) == 384

    def test_get_image_embeddings_empty(self, mock_sie_client: object) -> None:
        """Test getting embeddings for empty list."""
        embedding = SIEMultiModalEmbedding(model_name="openai/clip-vit-large-patch14")
        embedding._client = mock_sie_client

        results = embedding._get_image_embeddings([])

        assert results == []

    def test_get_image_embedding_with_bytesio(self, mock_sie_client: object) -> None:
        """Test getting embedding with BytesIO input."""
        embedding = SIEMultiModalEmbedding(model_name="openai/clip-vit-large-patch14")
        embedding._client = mock_sie_client

        image_bytes = BytesIO(b"\xff\xd8\xff\xe0" + b"\x00" * 100)
        result = embedding._get_image_embedding(image_bytes)

        assert len(result) == 384

    def test_encode_called_with_images(self, mock_sie_client: object, test_image_paths: list[str]) -> None:
        """Test that encode is called with images in Item."""
        embedding = SIEMultiModalEmbedding(model_name="openai/clip-vit-large-patch14")
        embedding._client = mock_sie_client

        embedding._get_image_embedding(test_image_paths[0])

        call_args = mock_sie_client.encode.call_args
        item = call_args[0][1]
        assert "images" in item
        assert item["images"] == [test_image_paths[0]]

    def test_text_embedding_still_works(self, mock_sie_client: object) -> None:
        """Test that text methods still work on the multimodal class."""
        embedding = SIEMultiModalEmbedding(model_name="openai/clip-vit-large-patch14")
        embedding._client = mock_sie_client

        result = embedding._get_text_embedding("Hello world")

        assert len(result) == 384

    def test_class_name(self) -> None:
        """Test class_name returns correct identifier."""
        assert SIEMultiModalEmbedding.class_name() == "SIEMultiModalEmbedding"

    def test_custom_model(self, mock_sie_client: object, test_image_paths: list[str]) -> None:
        """Test using a custom model name."""
        embedding = SIEMultiModalEmbedding(model_name="google/siglip-base-patch16-224")
        embedding._client = mock_sie_client

        embedding._get_image_embedding(test_image_paths[0])

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "google/siglip-base-patch16-224"


class TestSIEMultiModalEmbeddingAsync:
    """Tests for async SIEMultiModalEmbedding methods."""

    @pytest.mark.asyncio
    async def test_aget_image_embedding(self, mock_sie_async_client: object, test_image_paths: list[str]) -> None:
        """Test async getting embedding for image."""
        embedding = SIEMultiModalEmbedding(model_name="openai/clip-vit-large-patch14")
        embedding._async_client = mock_sie_async_client

        result = await embedding._aget_image_embedding(test_image_paths[0])

        assert len(result) == 384
        mock_sie_async_client.encode.assert_called()


class TestSIEEmbeddingAsync:
    """Tests for async SIEEmbedding methods."""

    @pytest.mark.asyncio
    async def test_aget_text_embedding(self, mock_sie_async_client: object) -> None:
        """Test async getting embedding for text."""
        embedding = SIEEmbedding(model_name="test-model")
        embedding._async_client = mock_sie_async_client

        result = await embedding._aget_text_embedding("Hello world")

        assert len(result) == 384
        mock_sie_async_client.encode.assert_called()

    @pytest.mark.asyncio
    async def test_aget_query_embedding(self, mock_sie_async_client: object) -> None:
        """Test async getting query embedding."""
        embedding = SIEEmbedding(model_name="test-model")
        embedding._async_client = mock_sie_async_client

        result = await embedding._aget_query_embedding("test query")

        assert len(result) == 384
        call_kwargs = mock_sie_async_client.encode.call_args.kwargs
        assert call_kwargs.get("options", {}).get("is_query") is True


class TestSIESparseEmbeddingFunction:
    """Tests for SIESparseEmbeddingFunction class.

    Used with LlamaIndex vector stores that support hybrid search.
    """

    def test_encode_queries_single(self, mock_sie_client: object) -> None:
        """Test encoding a single query."""
        sparse_fn = SIESparseEmbeddingFunction(model_name="test-model")
        sparse_fn._client = mock_sie_client

        indices, values = sparse_fn.encode_queries(["Hello world"])

        assert len(indices) == 1
        assert len(values) == 1
        assert len(indices[0]) == len(values[0])
        assert len(indices[0]) > 0

    def test_encode_queries_batch(self, mock_sie_client: object) -> None:
        """Test encoding multiple queries."""
        sparse_fn = SIESparseEmbeddingFunction(model_name="test-model")
        sparse_fn._client = mock_sie_client

        texts = ["Hello", "World", "Test"]
        indices, values = sparse_fn.encode_queries(texts)

        assert len(indices) == 3
        assert len(values) == 3

    def test_encode_queries_empty(self, mock_sie_client: object) -> None:
        """Test encoding empty list returns empty tuples."""
        sparse_fn = SIESparseEmbeddingFunction(model_name="test-model")
        sparse_fn._client = mock_sie_client

        indices, values = sparse_fn.encode_queries([])

        assert indices == []
        assert values == []
        mock_sie_client.encode.assert_not_called()

    def test_encode_documents_single(self, mock_sie_client: object) -> None:
        """Test encoding a single document."""
        sparse_fn = SIESparseEmbeddingFunction(model_name="test-model")
        sparse_fn._client = mock_sie_client

        indices, values = sparse_fn.encode_documents(["Hello world"])

        assert len(indices) == 1
        assert len(values) == 1

    def test_encode_documents_batch(self, mock_sie_client: object) -> None:
        """Test encoding multiple documents."""
        sparse_fn = SIESparseEmbeddingFunction(model_name="test-model")
        sparse_fn._client = mock_sie_client

        texts = ["Hello", "World", "Test"]
        indices, values = sparse_fn.encode_documents(texts)

        assert len(indices) == 3
        assert len(values) == 3

    def test_encode_documents_empty(self, mock_sie_client: object) -> None:
        """Test encoding empty list returns empty tuples."""
        sparse_fn = SIESparseEmbeddingFunction(model_name="test-model")
        sparse_fn._client = mock_sie_client

        indices, values = sparse_fn.encode_documents([])

        assert indices == []
        assert values == []
        mock_sie_client.encode.assert_not_called()

    def test_encode_queries_uses_is_query(self, mock_sie_client: object) -> None:
        """Test that encode_queries sets is_query=True."""
        sparse_fn = SIESparseEmbeddingFunction(model_name="test-model")
        sparse_fn._client = mock_sie_client

        sparse_fn.encode_queries(["test query"])

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("options", {}).get("is_query") is True
        assert call_kwargs.get("output_types") == ["sparse"]

    def test_encode_documents_no_is_query(self, mock_sie_client: object) -> None:
        """Test that encode_documents doesn't set is_query."""
        sparse_fn = SIESparseEmbeddingFunction(model_name="test-model")
        sparse_fn._client = mock_sie_client

        sparse_fn.encode_documents(["test doc"])

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        # Documents don't set is_query
        assert call_kwargs.get("options") is None
        assert call_kwargs.get("output_types") == ["sparse"]

    def test_custom_model(self, mock_sie_client: object) -> None:
        """Test using a custom model name."""
        sparse_fn = SIESparseEmbeddingFunction(model_name="custom/model-name")
        sparse_fn._client = mock_sie_client

        sparse_fn.encode_queries(["test"])

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "custom/model-name"

    def test_lazy_client_initialization(self) -> None:
        """Test that client is not created until first use."""
        sparse_fn = SIESparseEmbeddingFunction(model_name="test-model")

        assert sparse_fn._client is None
