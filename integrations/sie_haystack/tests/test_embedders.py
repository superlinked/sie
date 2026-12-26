"""Unit tests for SIE embedding components."""

from __future__ import annotations

from haystack import Document, Pipeline, component
from haystack.dataclasses import SparseEmbedding
from sie_haystack import (
    SIEDocumentEmbedder,
    SIEImageEmbedder,
    SIEMultivectorDocumentEmbedder,
    SIEMultivectorTextEmbedder,
    SIESparseDocumentEmbedder,
    SIESparseTextEmbedder,
    SIETextEmbedder,
)


class TestSIETextEmbedder:
    """Tests for SIETextEmbedder component."""

    def test_run_returns_embedding(self, mock_sie_client: object) -> None:
        """Test that run returns an embedding."""
        embedder = SIETextEmbedder(model="test-model")
        embedder._client = mock_sie_client

        result = embedder.run(text="Hello world")

        assert "embedding" in result
        assert isinstance(result["embedding"], list)
        assert len(result["embedding"]) == 384  # Default mock dim

    def test_run_uses_is_query_true(self, mock_sie_client: object) -> None:
        """Test that text embedder sets options.is_query=True."""
        embedder = SIETextEmbedder(model="test-model")
        embedder._client = mock_sie_client

        embedder.run(text="Test query")

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("options", {}).get("is_query") is True

    def test_custom_model(self, mock_sie_client: object) -> None:
        """Test using a custom model name."""
        embedder = SIETextEmbedder(model="custom/embedding-model")
        embedder._client = mock_sie_client

        embedder.run(text="Test")

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "custom/embedding-model"

    def test_warm_up_initializes_client(self) -> None:
        """Test that warm_up initializes the client."""
        embedder = SIETextEmbedder(model="test-model")
        assert embedder._client is None

        # Can't fully test without mocking, but verify method exists
        assert hasattr(embedder, "warm_up")


class TestSIEDocumentEmbedder:
    """Tests for SIEDocumentEmbedder component."""

    def test_run_embeds_documents(self, mock_sie_client: object, haystack_documents: list[Document]) -> None:
        """Test that run embeds documents."""
        embedder = SIEDocumentEmbedder(model="test-model")
        embedder._client = mock_sie_client

        result = embedder.run(documents=haystack_documents)

        assert "documents" in result
        assert len(result["documents"]) == len(haystack_documents)
        for doc in result["documents"]:
            assert doc.embedding is not None
            assert len(doc.embedding) == 384

    def test_run_empty_list(self, mock_sie_client: object) -> None:
        """Test that run handles empty document list."""
        embedder = SIEDocumentEmbedder(model="test-model")
        embedder._client = mock_sie_client

        result = embedder.run(documents=[])

        assert result == {"documents": []}

    def test_run_uses_is_query_false(self, mock_sie_client: object) -> None:
        """Test that document embedder doesn't pass is_query (defaults to False)."""
        embedder = SIEDocumentEmbedder(model="test-model")
        embedder._client = mock_sie_client

        embedder.run(documents=[Document(content="Test doc")])

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        # Document embedding doesn't pass options.is_query (server default is False)
        assert call_kwargs.get("options") is None

    def test_meta_fields_to_embed(self, mock_sie_client: object) -> None:
        """Test embedding with metadata fields."""
        embedder = SIEDocumentEmbedder(
            model="test-model",
            meta_fields_to_embed=["title"],
        )
        embedder._client = mock_sie_client

        docs = [Document(content="Content here", meta={"title": "My Title"})]
        embedder.run(documents=docs)

        call_args = mock_sie_client.encode.call_args
        items = call_args[0][1]
        # First item should include the title
        assert "My Title" in items[0]["text"]

    def test_custom_model(self, mock_sie_client: object) -> None:
        """Test using a custom model name."""
        embedder = SIEDocumentEmbedder(model="custom/embedding-model")
        embedder._client = mock_sie_client

        embedder.run(documents=[Document(content="Test")])

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "custom/embedding-model"

    def test_documents_are_modified_in_place(self, mock_sie_client: object) -> None:
        """Test that embeddings are stored on the original documents."""
        embedder = SIEDocumentEmbedder(model="test-model")
        embedder._client = mock_sie_client

        docs = [Document(content="Test doc")]
        result = embedder.run(documents=docs)

        # Both the input and output should have embeddings
        assert docs[0].embedding is not None
        assert result["documents"][0].embedding is not None


class TestSIESparseTextEmbedder:
    """Tests for SIESparseTextEmbedder component."""

    def test_run_returns_sparse_embedding(self, mock_sie_client: object) -> None:
        """Test that run returns a sparse embedding."""
        embedder = SIESparseTextEmbedder(model="test-model")
        embedder._client = mock_sie_client

        result = embedder.run(text="Hello world")

        embedding = result["sparse_embedding"]
        assert isinstance(embedding, SparseEmbedding)
        assert len(embedding.indices) == len(embedding.values) > 0

    def test_parts_of_a_sparse_embedding_can_be_read_by_name(self, mock_sie_client: object) -> None:
        embedder = SIESparseTextEmbedder(model="test-model")
        embedder._client = mock_sie_client

        embedding = embedder.run(text="Hello world")["sparse_embedding"]

        assert embedding["indices"] == embedding.indices
        assert "indices" in embedding
        assert "dense" not in embedding
        assert dict(embedding) == {"indices": embedding.indices, "values": embedding.values}
        assert SparseEmbedding(**embedding).to_dict() == embedding.to_dict()

    def test_connects_to_a_hybrid_retriever(self, mock_sie_client: object) -> None:
        """Hybrid retrievers declare ``query_sparse_embedding: SparseEmbedding``."""

        @component
        class HybridRetriever:
            @component.output_types(received=SparseEmbedding)
            def run(self, query_sparse_embedding: SparseEmbedding) -> dict[str, SparseEmbedding]:
                return {"received": query_sparse_embedding}

        embedder = SIESparseTextEmbedder(model="test-model")
        embedder._client = mock_sie_client
        pipeline = Pipeline()
        pipeline.add_component("embedder", embedder)
        pipeline.add_component("retriever", HybridRetriever())
        pipeline.connect("embedder.sparse_embedding", "retriever.query_sparse_embedding")

        result = pipeline.run({"embedder": {"text": "Hello world"}})

        assert result["retriever"]["received"].indices

    def test_run_uses_sparse_output_type(self, mock_sie_client: object) -> None:
        """Test that sparse embedder requests sparse output."""
        embedder = SIESparseTextEmbedder(model="test-model")
        embedder._client = mock_sie_client

        embedder.run(text="Test query")

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("output_types") == ["sparse"]

    def test_run_uses_is_query_true(self, mock_sie_client: object) -> None:
        """Test that sparse text embedder sets options.is_query=True."""
        embedder = SIESparseTextEmbedder(model="test-model")
        embedder._client = mock_sie_client

        embedder.run(text="Test query")

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("options", {}).get("is_query") is True

    def test_custom_model(self, mock_sie_client: object) -> None:
        """Test using a custom model name."""
        embedder = SIESparseTextEmbedder(model="custom/embedding-model")
        embedder._client = mock_sie_client

        embedder.run(text="Test")

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "custom/embedding-model"

    def test_warm_up_initializes_client(self) -> None:
        """Test that warm_up initializes the client."""
        embedder = SIESparseTextEmbedder(model="test-model")
        assert embedder._client is None

        # Can't fully test without mocking, but verify method exists
        assert hasattr(embedder, "warm_up")


class TestSIESparseDocumentEmbedder:
    """Tests for SIESparseDocumentEmbedder component."""

    def test_run_embeds_documents_with_sparse(
        self, mock_sie_client: object, haystack_documents: list[Document]
    ) -> None:
        """Test that run embeds documents with sparse embeddings."""
        embedder = SIESparseDocumentEmbedder(model="test-model")
        embedder._client = mock_sie_client

        result = embedder.run(documents=haystack_documents)

        assert "documents" in result
        assert len(result["documents"]) == len(haystack_documents)
        for doc in result["documents"]:
            sparse = doc.sparse_embedding
            assert isinstance(sparse, SparseEmbedding)
            assert len(sparse.indices) == len(sparse.values) > 0
            assert doc.meta["_sparse_embedding"] == sparse.to_dict()

    def test_run_empty_list(self, mock_sie_client: object) -> None:
        """Test that run handles empty document list."""
        embedder = SIESparseDocumentEmbedder(model="test-model")
        embedder._client = mock_sie_client

        result = embedder.run(documents=[])

        assert result == {"documents": []}

    def test_run_uses_sparse_output_type(self, mock_sie_client: object) -> None:
        """Test that document embedder requests sparse output."""
        embedder = SIESparseDocumentEmbedder(model="test-model")
        embedder._client = mock_sie_client

        embedder.run(documents=[Document(content="Test doc")])

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("output_types") == ["sparse"]

    def test_run_does_not_use_is_query(self, mock_sie_client: object) -> None:
        """Test that sparse document embedder doesn't pass is_query."""
        embedder = SIESparseDocumentEmbedder(model="test-model")
        embedder._client = mock_sie_client

        embedder.run(documents=[Document(content="Test doc")])

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        # Document embedding doesn't pass options.is_query (server default is False)
        assert call_kwargs.get("options") is None

    def test_meta_fields_to_embed(self, mock_sie_client: object) -> None:
        """Test embedding with metadata fields."""
        embedder = SIESparseDocumentEmbedder(
            model="test-model",
            meta_fields_to_embed=["title"],
        )
        embedder._client = mock_sie_client

        docs = [Document(content="Content here", meta={"title": "My Title"})]
        embedder.run(documents=docs)

        call_args = mock_sie_client.encode.call_args
        items = call_args[0][1]
        # First item should include the title
        assert "My Title" in items[0]["text"]

    def test_custom_model(self, mock_sie_client: object) -> None:
        """Test using a custom model name."""
        embedder = SIESparseDocumentEmbedder(model="custom/embedding-model")
        embedder._client = mock_sie_client

        embedder.run(documents=[Document(content="Test")])

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "custom/embedding-model"

    def test_documents_are_modified_in_place(self, mock_sie_client: object) -> None:
        """Test that sparse embeddings are stored on the original documents."""
        embedder = SIESparseDocumentEmbedder(model="test-model")
        embedder._client = mock_sie_client

        docs = [Document(content="Test doc")]
        result = embedder.run(documents=docs)

        # Both the input and output should have sparse embeddings in meta
        assert docs[0].meta.get("_sparse_embedding") is not None
        assert result["documents"][0].meta.get("_sparse_embedding") is not None


class TestSIEImageEmbedder:
    """Tests for SIEImageEmbedder component."""

    def test_run_returns_embeddings(self, mock_sie_client: object, test_image_paths: list[str]) -> None:
        """Test that run returns embeddings for images."""
        embedder = SIEImageEmbedder(model="openai/clip-vit-large-patch14")
        embedder._client = mock_sie_client

        result = embedder.run(images=test_image_paths)

        assert "embeddings" in result
        assert len(result["embeddings"]) == 2
        for emb in result["embeddings"]:
            assert isinstance(emb, list)
            assert len(emb) == 384

    def test_run_with_bytes(self, mock_sie_client: object, test_image_bytes: list[bytes]) -> None:
        """Test that run works with raw image bytes."""
        embedder = SIEImageEmbedder(model="openai/clip-vit-large-patch14")
        embedder._client = mock_sie_client

        result = embedder.run(images=test_image_bytes)

        assert "embeddings" in result
        assert len(result["embeddings"]) == 2

    def test_run_empty_list(self, mock_sie_client: object) -> None:
        """Test that run handles empty image list."""
        embedder = SIEImageEmbedder(model="openai/clip-vit-large-patch14")
        embedder._client = mock_sie_client

        result = embedder.run(images=[])

        assert result == {"embeddings": []}
        mock_sie_client.encode.assert_not_called()

    def test_encode_called_with_images(self, mock_sie_client: object, test_image_paths: list[str]) -> None:
        """Test that encode is called with images in Item."""
        embedder = SIEImageEmbedder(model="openai/clip-vit-large-patch14")
        embedder._client = mock_sie_client

        embedder.run(images=[test_image_paths[0]])

        call_args = mock_sie_client.encode.call_args
        items = call_args[0][1]
        assert len(items) == 1
        assert "images" in items[0]
        assert items[0]["images"] == [test_image_paths[0]]

    def test_custom_model(self, mock_sie_client: object, test_image_paths: list[str]) -> None:
        """Test using a custom model name."""
        embedder = SIEImageEmbedder(model="google/siglip-base-patch16-224")
        embedder._client = mock_sie_client

        embedder.run(images=test_image_paths)

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "google/siglip-base-patch16-224"

    def test_warm_up(self) -> None:
        """Test that warm_up method exists."""
        embedder = SIEImageEmbedder(model="test-model")
        assert embedder._client is None
        assert hasattr(embedder, "warm_up")


class TestSIEMultivectorTextEmbedder:
    """Tests for SIEMultivectorTextEmbedder component."""

    def test_run_returns_multivector(self, mock_sie_client: object) -> None:
        """Run returns per-token embeddings as list[list[float]]."""
        embedder = SIEMultivectorTextEmbedder(model="jinaai/jina-colbert-v2")
        embedder._client = mock_sie_client

        result = embedder.run(text="What is vector search?")

        assert "multivector_embedding" in result
        mv = result["multivector_embedding"]
        assert isinstance(mv, list)
        assert all(isinstance(token_vec, list) for token_vec in mv)
        assert all(isinstance(v, float) for v in mv[0])
        assert len(mv[0]) == 128  # DEFAULT_MULTIVECTOR_TOKEN_DIM

    def test_output_types_set_to_multivector(self, mock_sie_client: object) -> None:
        """encode() is called with output_types=["multivector"]."""
        embedder = SIEMultivectorTextEmbedder(model="jinaai/jina-colbert-v2")
        embedder._client = mock_sie_client

        embedder.run(text="test")

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("output_types") == ["multivector"]

    def test_is_query_flag_set(self, mock_sie_client: object) -> None:
        """Query embeddings pass is_query=True."""
        embedder = SIEMultivectorTextEmbedder(model="jinaai/jina-colbert-v2")
        embedder._client = mock_sie_client

        embedder.run(text="test")

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("options") == {"is_query": True}

    def test_custom_model(self, mock_sie_client: object) -> None:
        """Custom model name is forwarded to encode()."""
        embedder = SIEMultivectorTextEmbedder(model="answerdotai/answerai-colbert-small-v1")
        embedder._client = mock_sie_client

        embedder.run(text="test")

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "answerdotai/answerai-colbert-small-v1"

    def test_warm_up(self) -> None:
        """warm_up initializes the client."""
        embedder = SIEMultivectorTextEmbedder(model="test-model")
        assert embedder._client is None
        assert hasattr(embedder, "warm_up")

    def test_lazy_client_initialization(self) -> None:
        """Client is not created until first use."""
        embedder = SIEMultivectorTextEmbedder(model="test-model")
        assert embedder._client is None


class TestSIEMultivectorDocumentEmbedder:
    """Tests for SIEMultivectorDocumentEmbedder component."""

    def test_run_stores_multivector_on_meta(self, mock_sie_client: object, haystack_documents: list[Document]) -> None:
        """Multivector embeddings are stored on doc.meta['_multivector_embedding']."""
        embedder = SIEMultivectorDocumentEmbedder(model="jinaai/jina-colbert-v2")
        embedder._client = mock_sie_client

        result = embedder.run(documents=haystack_documents)

        assert "documents" in result
        for doc in result["documents"]:
            mv = doc.meta.get("_multivector_embedding")
            assert mv is not None
            assert isinstance(mv, list)
            assert all(isinstance(token_vec, list) for token_vec in mv)
            assert len(mv[0]) == 128

    def test_run_empty_documents(self, mock_sie_client: object) -> None:
        """Empty documents list returns empty without calling SIE."""
        embedder = SIEMultivectorDocumentEmbedder(model="jinaai/jina-colbert-v2")
        embedder._client = mock_sie_client

        result = embedder.run(documents=[])

        assert result == {"documents": []}
        mock_sie_client.encode.assert_not_called()

    def test_output_types_set_to_multivector(self, mock_sie_client: object) -> None:
        """encode() is called with output_types=["multivector"]."""
        embedder = SIEMultivectorDocumentEmbedder(model="jinaai/jina-colbert-v2")
        embedder._client = mock_sie_client

        embedder.run(documents=[Document(content="test")])

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("output_types") == ["multivector"]

    def test_no_is_query_flag(self, mock_sie_client: object) -> None:
        """Document embeddings do not set is_query."""
        embedder = SIEMultivectorDocumentEmbedder(model="jinaai/jina-colbert-v2")
        embedder._client = mock_sie_client

        embedder.run(documents=[Document(content="test")])

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert "options" not in call_kwargs or call_kwargs.get("options") is None

    def test_meta_fields_to_embed(self, mock_sie_client: object) -> None:
        """Metadata fields are prepended to document text."""
        embedder = SIEMultivectorDocumentEmbedder(
            model="jinaai/jina-colbert-v2",
            meta_fields_to_embed=["category"],
        )
        embedder._client = mock_sie_client

        docs = [Document(content="Python is great.", meta={"category": "programming"})]
        embedder.run(documents=docs)

        call_args = mock_sie_client.encode.call_args
        items = call_args[0][1]
        assert items[0]["text"] == "programming Python is great."

    def test_custom_model(self, mock_sie_client: object) -> None:
        """Custom model name is forwarded to encode()."""
        embedder = SIEMultivectorDocumentEmbedder(model="answerdotai/answerai-colbert-small-v1")
        embedder._client = mock_sie_client

        embedder.run(documents=[Document(content="test")])

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "answerdotai/answerai-colbert-small-v1"
