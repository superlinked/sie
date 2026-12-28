"""SIE integration for LlamaIndex.

Provides embeddings, reranking, and extraction using SIE's inference server.

Example:
    >>> from llama_index.core import Settings, VectorStoreIndex
    >>> from sie_llamaindex import SIEEmbedding, SIENodePostprocessor
    >>>
    >>> # Set SIE as the embedding model
    >>> Settings.embed_model = SIEEmbedding(base_url="http://localhost:8080", model_name="BAAI/bge-m3")
    >>>
    >>> # Create index and add reranking
    >>> index = VectorStoreIndex.from_documents(documents)
    >>> reranker = SIENodePostprocessor(
    ...     base_url="http://localhost:8080", model="jinaai/jina-reranker-v2-base-multilingual"
    ... )
    >>> query_engine = index.as_query_engine(node_postprocessors=[reranker])

Hybrid search example:
    >>> from llama_index.vector_stores.qdrant import QdrantVectorStore
    >>> from sie_llamaindex import SIEEmbedding, SIESparseEmbeddingFunction
    >>>
    >>> sparse_embed_fn = SIESparseEmbeddingFunction(model_name="BAAI/bge-m3")
    >>> vector_store = QdrantVectorStore(
    ...     client=qdrant_client,
    ...     collection_name="hybrid_docs",
    ...     enable_hybrid=True,
    ...     sparse_doc_fn=sparse_embed_fn.encode_documents,
    ...     sparse_query_fn=sparse_embed_fn.encode_queries,
    ... )
"""

from sie_llamaindex.embeddings import SIEEmbedding, SIEMultiModalEmbedding, SIESparseEmbeddingFunction
from sie_llamaindex.extractors import SIEExtractorTool, create_sie_extractor_tool
from sie_llamaindex.rerankers import SIENodePostprocessor

__all__ = [
    "SIEEmbedding",
    "SIEExtractorTool",
    "SIEMultiModalEmbedding",
    "SIENodePostprocessor",
    "SIESparseEmbeddingFunction",
    "create_sie_extractor_tool",
]
