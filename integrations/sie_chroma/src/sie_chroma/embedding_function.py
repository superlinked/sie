"""SIE embedding functions for ChromaDB.

Provides custom embedding functions that use SIE for generating embeddings:
- SIEEmbeddingFunction: Dense embeddings for standard Chroma collections
- SIESparseEmbeddingFunction: Sparse embeddings for Chroma Cloud hybrid search
"""

from __future__ import annotations

from typing import Any

from chromadb import Documents, EmbeddingFunction, Embeddings, SparseEmbeddingFunction, SparseVector
from chromadb.utils.embedding_functions import register_embedding_function, register_sparse_embedding_function
from sie_sdk import SIEClient
from sie_sdk.encoding import dense_embedding, sparse_embedding_dict
from sie_sdk.types import Item

SparseEmbeddings = list[SparseVector]


@register_embedding_function
class SIEEmbeddingFunction(EmbeddingFunction[Documents]):
    """Embedding function using SIE for ChromaDB collections.

    This class implements ChromaDB's EmbeddingFunction protocol,
    allowing SIE to generate embeddings for document storage and retrieval.

    Example:
        >>> embedding_function = SIEEmbeddingFunction(
        ...     base_url="http://localhost:8080",
        ...     model="BAAI/bge-m3",
        ... )
        >>> collection = client.create_collection(
        ...     name="my_collection",
        ...     embedding_function=embedding_function,
        ... )
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        model: str = "BAAI/bge-m3",
        *,
        gpu: str | None = None,
        options: dict[str, Any] | None = None,
        timeout_s: float = 180.0,
    ) -> None:
        """Initialize SIE embedding function.

        Args:
            base_url: SIE server URL.
            model: Model name for embedding.
            gpu: GPU type for routing (e.g., "l4", "a100").
            options: Model-specific options.
            timeout_s: Request timeout in seconds.
        """
        self._base_url = base_url
        self._model = model
        self._gpu = gpu
        self._options = options
        self._timeout_s = timeout_s
        self._client: Any = None

    @property
    def client(self) -> Any:
        """Lazily initialize the SIE client."""
        if self._client is None:
            self._client = SIEClient(
                self._base_url,
                timeout_s=self._timeout_s,
                gpu=self._gpu,
                options=self._options,
            )
        return self._client

    @staticmethod
    def name() -> str:
        """Name under which ChromaDB stores this function with a collection."""
        return "sie"

    def get_config(self) -> dict[str, Any]:
        """Settings ChromaDB stores with a collection, to rebuild this function when it is opened again."""
        return {
            "base_url": self._base_url,
            "model": self._model,
            "gpu": self._gpu,
            "options": self._options,
            "timeout_s": self._timeout_s,
        }

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> SIEEmbeddingFunction:
        """Rebuild the function from :meth:`get_config`."""
        return SIEEmbeddingFunction(**config)

    def __call__(self, input: Documents) -> Embeddings:
        """Generate embeddings for documents.

        Args:
            input: List of document texts to embed.

        Returns:
            List of embedding vectors as numpy arrays (ChromaDB's expected format).
        """
        return self._encode(input, options=None)

    def embed_query(self, input: Documents) -> Embeddings:
        """Generate embeddings for query texts.

        ChromaDB calls this for ``query_texts``. Uses is_query=True for
        asymmetric models.

        Args:
            input: List of query texts to embed.

        Returns:
            List of embedding vectors as numpy arrays (ChromaDB's expected format).
        """
        return self._encode(input, options={"is_query": True})

    def _encode(self, texts: Documents, *, options: dict[str, Any] | None) -> Embeddings:
        if not texts:
            return []

        import numpy as np

        items = [Item(text=text) for text in texts]

        results = self.client.encode(
            self._model,
            items,
            output_types=["dense"],
            options=options,
        )

        embeddings: Embeddings = []
        for result in results:
            dense = dense_embedding(result)
            # ChromaDB expects numpy arrays (Embeddings = List[numpy.ndarray])
            embeddings.append(np.array(dense, dtype=np.float32))

        return embeddings


@register_sparse_embedding_function
class SIESparseEmbeddingFunction(SparseEmbeddingFunction[Documents]):
    """Sparse embedding function using SIE for ChromaDB Cloud hybrid search.

    This class generates sparse embeddings for use with Chroma Cloud's
    hybrid search feature. Use with SparseVectorIndexConfig.

    Example:
        >>> from chromadb.cloud import SparseVectorIndexConfig, K
        >>> sparse_ef = SIESparseEmbeddingFunction(
        ...     base_url="http://localhost:8080",
        ...     model="BAAI/bge-m3",
        ... )
        >>> # Configure sparse index on collection schema
        >>> schema.create_index(
        ...     key="sparse_embedding",
        ...     config=SparseVectorIndexConfig(source_key=K.DOCUMENT, embedding_function=sparse_ef),
        ... )

    For hybrid search, combine with dense embeddings using Rrf:
        >>> from chromadb.cloud import Rrf, Knn
        >>> hybrid_rank = Rrf(
        ...     ranks=[
        ...         Knn(query="search text", return_rank=True),  # dense
        ...         Knn(query="search text", key="sparse_embedding", return_rank=True),
        ...     ],
        ...     weights=[0.7, 0.3],
        ... )
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        model: str = "BAAI/bge-m3",
        *,
        gpu: str | None = None,
        options: dict[str, Any] | None = None,
        timeout_s: float = 180.0,
    ) -> None:
        """Initialize SIE sparse embedding function.

        Args:
            base_url: SIE server URL.
            model: Model name for embedding. Must support sparse output (e.g., BAAI/bge-m3).
            gpu: GPU type for routing (e.g., "l4", "a100").
            options: Model-specific options.
            timeout_s: Request timeout in seconds.
        """
        self._base_url = base_url
        self._model = model
        self._gpu = gpu
        self._options = options
        self._timeout_s = timeout_s
        self._client: Any = None

    @property
    def client(self) -> Any:
        """Lazily initialize the SIE client."""
        if self._client is None:
            self._client = SIEClient(
                self._base_url,
                timeout_s=self._timeout_s,
                gpu=self._gpu,
                options=self._options,
            )
        return self._client

    @staticmethod
    def name() -> str:
        """Name under which ChromaDB stores this function with a collection."""
        return "sie_sparse"

    def get_config(self) -> dict[str, Any]:
        """Settings ChromaDB stores with a collection, to rebuild this function when it is opened again."""
        return {
            "base_url": self._base_url,
            "model": self._model,
            "gpu": self._gpu,
            "options": self._options,
            "timeout_s": self._timeout_s,
        }

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> SIESparseEmbeddingFunction:
        """Rebuild the function from :meth:`get_config`."""
        return SIESparseEmbeddingFunction(**config)

    def __call__(self, input: Documents) -> SparseEmbeddings:
        """Generate sparse embeddings for documents.

        Args:
            input: List of document texts to embed.

        Returns:
            List of sparse vectors as ChromaDB's SparseVector.
        """
        return self._encode(input, options=None)

    def embed_query(self, input: Documents) -> SparseEmbeddings:
        """Generate sparse embeddings for query texts.

        ChromaDB calls this for string queries. Uses is_query=True for
        asymmetric models.

        Args:
            input: List of query texts to embed.

        Returns:
            List of sparse vectors as ChromaDB's SparseVector.
        """
        return self._encode(input, options={"is_query": True})

    def _encode(self, texts: Documents, *, options: dict[str, Any] | None) -> SparseEmbeddings:
        if not texts:
            return []

        items = [Item(text=text) for text in texts]

        results = self.client.encode(
            self._model,
            items,
            output_types=["sparse"],
            options=options,
        )

        return [_sparse_vector(sparse_embedding_dict(result)) for result in results]


def _sparse_vector(weights: dict[int, float]) -> SparseVector:
    """``weights`` as a SparseVector, which accepts ascending indices only."""
    indices = sorted(weights)
    return SparseVector(indices=indices, values=[weights[index] for index in indices])
