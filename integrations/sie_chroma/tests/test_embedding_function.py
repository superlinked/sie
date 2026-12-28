"""Unit tests for SIE ChromaDB embedding functions."""

from __future__ import annotations

import contextlib
import uuid
from pathlib import Path

import chromadb
import numpy as np
from chromadb import Documents, EmbeddingFunction, Embeddings, K, Schema, SparseVector, SparseVectorIndexConfig
from sie_chroma import SIEEmbeddingFunction, SIESparseEmbeddingFunction


class TestSIEEmbeddingFunction:
    """Tests for SIEEmbeddingFunction.

    ChromaDB use case: Vector database for semantic search, RAG pipelines,
    and similarity-based retrieval.

    Note: ChromaDB's Embeddings type is List[numpy.ndarray], so embeddings
    are expected to be numpy arrays, not Python lists.
    """

    def test_embed_documents(self, mock_sie_client: object, sample_documents: list[str]) -> None:
        """Test embedding documents for collection storage."""
        embedding_function = SIEEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embeddings = embedding_function(sample_documents)

        assert isinstance(embeddings, list)
        assert len(embeddings) == len(sample_documents)
        # ChromaDB expects numpy arrays for each embedding
        for embedding in embeddings:
            assert isinstance(embedding, np.ndarray)
            assert len(embedding) == 384  # Default dim

    def test_embed_empty_list_no_client_call(self, mock_sie_client: object) -> None:
        """Test that empty input doesn't call the client.

        Note: ChromaDB validates against empty embeddings, so we just verify
        that our implementation short-circuits before calling the client.
        """
        embedding_function = SIEEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        # Call with empty - our implementation returns [] before calling client
        # But ChromaDB's validation might throw, so we catch it
        with contextlib.suppress(ValueError):
            embedding_function([])

        # The key test: client.encode should NOT have been called
        mock_sie_client.encode.assert_not_called()

    def test_embed_single_document(self, mock_sie_client: object) -> None:
        """Test embedding a single document."""
        embedding_function = SIEEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embeddings = embedding_function(["Single document"])

        assert len(embeddings) == 1
        assert isinstance(embeddings[0], np.ndarray)
        assert len(embeddings[0]) == 384

    def test_deterministic_embeddings(self, mock_sie_client: object) -> None:
        """Test that same text produces same embedding."""
        embedding_function = SIEEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        docs = ["Machine learning is fascinating."]
        embeddings1 = embedding_function(docs)
        embeddings2 = embedding_function(docs)

        np.testing.assert_array_equal(embeddings1[0], embeddings2[0])

    def test_different_documents_different_embeddings(self, mock_sie_client: object) -> None:
        """Test that different documents produce different embeddings."""
        embedding_function = SIEEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embeddings = embedding_function(["Machine learning", "Weather forecast"])

        # Embeddings should be different
        assert not np.array_equal(embeddings[0], embeddings[1])

    def test_custom_model(self, mock_sie_client: object, sample_documents: list[str]) -> None:
        """Test using a custom model name."""
        embedding_function = SIEEmbeddingFunction(model="custom/embedding-model")
        embedding_function._client = mock_sie_client

        embedding_function(sample_documents[:1])

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "custom/embedding-model"

    def test_lazy_client_initialization(self) -> None:
        """Test that client is not created until first use."""
        embedding_function = SIEEmbeddingFunction(model="test-model")

        # Client should not be initialized yet
        assert embedding_function._client is None

    def test_embedding_function_interface(self, mock_sie_client: object, sample_documents: list[str]) -> None:
        """Test that embedding function follows ChromaDB interface."""
        embedding_function = SIEEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        # Should be callable
        assert callable(embedding_function)

        # Should accept Documents (list[str])
        result = embedding_function(sample_documents)

        # Should return Embeddings (list[numpy.ndarray])
        assert isinstance(result, list)
        assert all(isinstance(e, np.ndarray) for e in result)
        assert all(e.dtype == np.float32 for e in result)

    def test_normalized_embeddings(self, mock_sie_client: object) -> None:
        """Test that embeddings are unit vectors (normalized)."""
        embedding_function = SIEEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embeddings = embedding_function(["Test document"])

        # Calculate norm using numpy
        embedding = embeddings[0]
        norm = np.linalg.norm(embedding)

        # Should be approximately 1
        assert abs(norm - 1.0) < 0.01

    def test_output_types_set_to_dense(self, mock_sie_client: object, sample_documents: list[str]) -> None:
        """Test that output_types is set to dense for embeddings."""
        embedding_function = SIEEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embedding_function(sample_documents[:1])

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("output_types") == ["dense"]


class TestSIESparseEmbeddingFunction:
    """Tests for SIESparseEmbeddingFunction.

    Chroma Cloud use case: Hybrid search combining dense and sparse vectors
    using Reciprocal Rank Fusion (RRF).
    """

    def test_embed_documents_returns_sparse(self, mock_sie_client: object, sample_documents: list[str]) -> None:
        """Test embedding documents returns sparse embeddings."""
        embedding_function = SIESparseEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embeddings = embedding_function(sample_documents)

        assert isinstance(embeddings, list)
        assert len(embeddings) == len(sample_documents)
        for embedding in embeddings:
            assert isinstance(embedding, SparseVector)
            assert len(embedding.indices) == len(embedding.values) > 0

    def test_embed_empty_list_no_client_call(self, mock_sie_client: object) -> None:
        """Test that empty input doesn't call the client (ChromaDB itself refuses an empty result)."""
        embedding_function = SIESparseEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        with contextlib.suppress(ValueError):
            embedding_function([])

        assert embedding_function.embed_query([]) == []
        mock_sie_client.encode.assert_not_called()

    def test_embed_single_document(self, mock_sie_client: object) -> None:
        """Test embedding a single document."""
        embedding_function = SIESparseEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embeddings = embedding_function(["Single document"])

        assert len(embeddings) == 1
        assert isinstance(embeddings[0], SparseVector)
        assert len(embeddings[0].indices) > 0

    def test_deterministic_sparse_embeddings(self, mock_sie_client: object) -> None:
        """Test that same text produces same sparse embedding."""
        embedding_function = SIESparseEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        docs = ["Machine learning is fascinating."]
        embeddings1 = embedding_function(docs)
        embeddings2 = embedding_function(docs)

        assert embeddings1[0] == embeddings2[0]

    def test_different_documents_different_sparse_embeddings(self, mock_sie_client: object) -> None:
        """Test that different documents produce different sparse embeddings."""
        embedding_function = SIESparseEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embeddings = embedding_function(["Machine learning", "Weather forecast"])

        # Embeddings should be different
        assert embeddings[0] != embeddings[1]

    def test_output_types_set_to_sparse(self, mock_sie_client: object, sample_documents: list[str]) -> None:
        """Test that output_types is set to sparse."""
        embedding_function = SIESparseEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embedding_function(sample_documents[:1])

        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs.get("output_types") == ["sparse"]

    def test_custom_model(self, mock_sie_client: object, sample_documents: list[str]) -> None:
        """Test using a custom model name."""
        embedding_function = SIESparseEmbeddingFunction(model="custom/embedding-model")
        embedding_function._client = mock_sie_client

        embedding_function(sample_documents[:1])

        call_args = mock_sie_client.encode.call_args
        assert call_args[0][0] == "custom/embedding-model"

    def test_lazy_client_initialization(self) -> None:
        """Test that client is not created until first use."""
        embedding_function = SIESparseEmbeddingFunction(model="test-model")

        # Client should not be initialized yet
        assert embedding_function._client is None

    def test_sparse_embedding_function_interface(self, mock_sie_client: object, sample_documents: list[str]) -> None:
        """Test that sparse embedding function follows expected interface."""
        embedding_function = SIESparseEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        # Should be callable
        assert callable(embedding_function)

        # Should accept Documents (list[str])
        result = embedding_function(sample_documents)

        # Should return SparseEmbeddings (list[SparseVector])
        assert isinstance(result, list)
        assert all(isinstance(e, SparseVector) for e in result)

    def test_indices_are_put_in_ascending_order(self, mock_sie_client: object) -> None:
        """The server may answer in any order; SparseVector refuses all but ascending indices."""
        mock_sie_client.encode.side_effect = None
        mock_sie_client.encode.return_value = [
            {"sparse": {"indices": np.array([7, 2, 5]), "values": np.array([0.75, 0.25, 0.5])}}
        ]
        embedding_function = SIESparseEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        assert embedding_function(["text"]) == [SparseVector(indices=[2, 5, 7], values=[0.25, 0.5, 0.75])]

    def test_sparse_index_accepts_the_function_and_restores_it(self) -> None:
        """The documented use: a sparse index that embeds each document."""
        settings = {"base_url": "https://sie.example.com", "model": "my/model", "timeout_s": 5.0}
        schema = Schema().create_index(
            key="sparse_embedding",
            config=SparseVectorIndexConfig(
                source_key=K.DOCUMENT, embedding_function=SIESparseEmbeddingFunction(**settings)
            ),
        )

        restored = Schema.deserialize_from_json(schema.serialize_to_json())

        function = restored.keys["sparse_embedding"].sparse_vector.sparse_vector_index.config.embedding_function
        assert isinstance(function, SIESparseEmbeddingFunction)
        assert function.get_config() == {**settings, "gpu": None, "options": None}


class TestReopenedCollection:
    """ChromaDB stores the function's name and settings with the collection."""

    def test_collection_opened_without_a_function_keeps_the_model(self, tmp_path: Path) -> None:
        settings = {
            "base_url": "https://sie.example.com",
            "model": "my/model",
            "gpu": "l4",
            "options": {"normalize": False},
            "timeout_s": 5.0,
        }
        chromadb.PersistentClient(tmp_path).create_collection(
            "papers", embedding_function=SIEEmbeddingFunction(**settings)
        )

        reopened = chromadb.PersistentClient(tmp_path).get_collection("papers")

        function = reopened.configuration["embedding_function"]
        assert isinstance(function, SIEEmbeddingFunction)
        assert function.get_config() == settings

    def test_collection_stored_without_a_name_still_opens(self, tmp_path: Path, mock_sie_client: object) -> None:
        """Collections written before the function had a name are stored as ``legacy``."""

        class Unnamed(EmbeddingFunction[Documents]):
            def __init__(self) -> None:
                pass

            def __call__(self, input: Documents) -> Embeddings:
                return [np.ones(384, dtype=np.float32) for _ in input]

        chromadb.PersistentClient(tmp_path).create_collection("papers", embedding_function=Unnamed()).add(
            ids=["1"], documents=["text"]
        )
        embedding_function = SIEEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        reopened = chromadb.PersistentClient(tmp_path).get_or_create_collection(
            "papers", embedding_function=embedding_function
        )

        assert reopened.query(query_texts=["text"], n_results=1)["ids"] == [["1"]]
        assert mock_sie_client.encode.call_args.kwargs["options"] == {"is_query": True}


class TestQueryMode:
    """ChromaDB embeds ``query_texts`` through ``embed_query``, so asymmetric
    models must see ``is_query=True`` there and only there.
    """

    def test_collection_query_texts_encode_as_queries(
        self, mock_sie_client: object, sample_documents: list[str]
    ) -> None:
        embedding_function = SIEEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client
        collection = chromadb.EphemeralClient().create_collection(
            name=f"sie-query-mode-{uuid.uuid4().hex}",
            embedding_function=embedding_function,
        )

        collection.add(ids=[str(i) for i in range(len(sample_documents))], documents=sample_documents)
        assert mock_sie_client.encode.call_args.kwargs["options"] is None

        result = collection.query(query_texts=["How do neural networks learn?"], n_results=2)
        assert mock_sie_client.encode.call_args.kwargs["options"] == {"is_query": True}
        assert len(result["ids"][0]) == 2

    def test_embed_query_returns_dense_vectors(self, mock_sie_client: object) -> None:
        embedding_function = SIEEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embeddings = embedding_function.embed_query(["What is machine learning?"])

        assert len(embeddings) == 1
        assert isinstance(embeddings[0], np.ndarray)
        assert len(embeddings[0]) == 384
        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs["output_types"] == ["dense"]
        assert call_kwargs["options"] == {"is_query": True}

    def test_sparse_embed_query_encodes_as_query(self, mock_sie_client: object) -> None:
        embedding_function = SIESparseEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embeddings = embedding_function.embed_query(["What is machine learning?"])

        assert len(embeddings) == 1
        assert isinstance(embeddings[0], SparseVector)
        call_kwargs = mock_sie_client.encode.call_args.kwargs
        assert call_kwargs["output_types"] == ["sparse"]
        assert call_kwargs["options"] == {"is_query": True}

    def test_sparse_documents_do_not_encode_as_queries(
        self, mock_sie_client: object, sample_documents: list[str]
    ) -> None:
        embedding_function = SIESparseEmbeddingFunction(model="test-model")
        embedding_function._client = mock_sie_client

        embedding_function(sample_documents)

        assert mock_sie_client.encode.call_args.kwargs["options"] is None
