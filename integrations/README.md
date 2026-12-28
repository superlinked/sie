# SIE Framework Integrations

This directory contains framework integrations for the Search Inference Engine (SIE).
These packages connect frameworks to SIE through the Python and TypeScript SDKs
or compatible APIs.

## Available Integrations

| Package | Framework | Install | Status |
|---------|-----------|---------|--------|
| `sie-chroma` | Chroma | `pip install sie-chroma` | Ready |
| [`sie-cognee`](./sie_cognee) | Cognee (Python) | [Install from source](./sie_cognee/README.md) | Source preview |
| [`@superlinked/sie-cognee`](./sie_ts_cognee) | Cognee (TypeScript / Node.js) | [Install from source](./sie_ts_cognee/README.md) | Source preview |
| `sie-crewai` | CrewAI | `pip install sie-crewai` | Ready |
| `sie-dspy` | DSPy | `pip install sie-dspy` | Ready |
| `sie-haystack` | Haystack | `pip install sie-haystack` | Ready |
| `sie-lancedb` | LanceDB | `pip install sie-lancedb` | Ready |
| `sie-langchain` | LangChain | `pip install sie-langchain` | Ready |
| `sie-llamaindex` | LlamaIndex | `pip install sie-llamaindex` | Ready |
| `sie-qdrant` | Qdrant | `pip install sie-qdrant` | Ready |
| `sie-weaviate` | Weaviate | `pip install sie-weaviate` | Ready |

## Quick Start

Start with the [four Cognee examples](../examples/cognee) for memory, document
reading, typed decisions and learning from corrections. Cognee stores and
searches memory; SIE supplies inference. The helpers retain source text and IDs
for inspection. A [TypeScript version](../examples/cognee/typescript) uses
Cognee's native Node.js SDK with the SIE TypeScript SDK.

```python
# LangChain example
from sie_langchain import SIEEmbeddings

embeddings = SIEEmbeddings(
    base_url="http://localhost:8080",
    model="BAAI/bge-m3"
)

# Use with any LangChain vector store
from langchain_chroma import Chroma
vectorstore = Chroma.from_documents(documents, embeddings)
```

A native `sie-server serve` on the same machine needs no token. The `sie-server`
images require one from 0.14.0. Set `SIE_BASE_URL=http://localhost:8080` and
`SIE_API_KEY=<token>`, and the integrations send the token to that server.

## Directory Structure

```
integrations/
├── README.md                    # This file
├── conftest.py                  # Shared pytest fixtures
├── sie_langchain/               # LangChain integration
│   ├── pyproject.toml
│   ├── src/sie_langchain/
│   │   ├── __init__.py
│   │   ├── embeddings.py        # SIEEmbeddings
│   │   ├── rerankers.py         # SIEReranker
│   │   └── extractors.py        # SIEExtractor
│   └── tests/
├── sie_llamaindex/              # LlamaIndex integration
│   └── ...
└── ...
```

## Development

### Prerequisites

```bash
# Install all packages including integrations
uv sync --all-packages

# Or install a specific integration for development
cd integrations/sie_langchain
uv sync
```

### Testing Strategy

We use a layered testing approach:

| Layer | Responsibility | What We Test |
|-------|----------------|--------------|
| **Unit tests** | Mock `SIEClient` | Framework interface compliance |
| **Integration tests** | Real SIE server | End-to-end functionality |

**Unit tests** (run on every PR):

```bash
# Run all unit tests (excludes integration by default)
mise run test

# Run tests for a specific integration
mise run test -- integrations/sie_langchain/tests/
```

**Integration tests** (require running server):

```bash
# Start SIE server
mise run serve -- -d cpu -p 8080

# Run all integration tests
mise run test -- -i

# Run integration tests for specific package
mise run test -- -i integrations/sie_langchain/
```

Hosted CI runs these suites against a real CPU server in the advisory
`Real models / CPU` job. See [CONTRIBUTING.md](../CONTRIBUTING.md#hosted-ci-equivalents)
to run the same lane locally.

### Creating a New Integration

1. Create the package directory:

   ```bash
   mkdir -p integrations/sie_myframework/src/sie_myframework
   mkdir -p integrations/sie_myframework/tests
   ```

2. Create `pyproject.toml`:

   ```toml
   [project]
   name = "sie-myframework"
   version = "0.1.0"
   description = "SIE integration for MyFramework"
   dependencies = [
       "sie-sdk>=0.1.0",
       "myframework-core>=1.0",
   ]

   [build-system]
   requires = ["hatchling"]
   build-backend = "hatchling.build"

   [tool.hatch.build.targets.wheel]
   packages = ["src/sie_myframework"]
   ```

3. Implement the framework interface in `src/sie_myframework/`

4. Add tests using the shared fixtures from `conftest.py`

### Shared Fixtures

The `conftest.py` file provides common fixtures for all integrations:

- `mock_sie_client` - `SIEClient` mock autospecced from the SDK. A call with an
  argument the SDK does not accept raises `TypeError`. Change a method's behavior
  through its `side_effect` or `return_value` rather than assigning a new mock.
- `mock_sie_async_client` - The same for `SIEAsyncClient`
- `extract_error_text` and `extract_item_error` - Item text for which the mocks
  return a per-item extract `error`, and that error
- `sie_server_url` - URL of running SIE server (for integration tests)

Example usage:

```python
def test_embeddings(mock_sie_client):
    embeddings = SIEEmbeddings(client=mock_sie_client, model="test-model")
    result = embeddings.embed_query("Hello")
    assert len(result) == 384  # Mock returns 384-dim embeddings
```

## Framework Primitives Mapping

Each SIE primitive maps to framework-specific interfaces:

| SIE Primitive | LangChain | LlamaIndex | Haystack | CrewAI | DSPy | Chroma | LanceDB |
|---------------|-----------|------------|----------|--------|------|--------|---------|
| `encode()` | `Embeddings` | `BaseEmbedding` | `SIETextEmbedder`, `SIEDocumentEmbedder` | OpenAI-compatible API | `SIEEmbedder` | `EmbeddingFunction` | `EmbeddingFunction` (dense + multivector) |
| `score()` | `BaseDocumentCompressor` | `BaseNodePostprocessor` | `SIERanker` | `SIERerankerTool` | `SIEReranker` | N/A | `Reranker` (hybrid search) |
| `extract()` | `BaseTool` | `FunctionTool` | `SIEExtractor` | `SIEExtractorTool` | `SIEExtractor` | N/A | `SIEExtractor` (table enrichment) |

## When to Use Integrations vs SDK Directly

Framework integrations implement **callback protocols** - the framework calls SIE automatically during its pipeline. This is valuable when frameworks have standardized interfaces.

| Use Case | Recommendation | Why |
|----------|---------------|-----|
| **Dense embeddings** | Framework integrations | Frameworks have standard interfaces (`Embeddings`, `BaseEmbedding`, etc.) |
| **Sparse/hybrid search** | Framework integrations | Most frameworks support sparse via `SIESparseEncoder`/`SIESparseEmbedder` |
| **Reranking** | Framework integrations | All frameworks have reranker interfaces (works with ColBERT models too!) |
| **Entity extraction** | Framework integrations | All frameworks have tool/component interfaces |
| **Multivector/ColBERT encoding** | Haystack, Qdrant, Weaviate integrations, or SDK directly | Haystack has `SIEMultivectorTextEmbedder`/`SIEMultivectorDocumentEmbedder`. Qdrant and Weaviate vectorizers support `output_types=["multivector"]`. Others: use SDK |
| **Multimodal (CLIP, ColPali)** | LlamaIndex / Haystack integrations, or SDK directly | LlamaIndex has `SIEMultiModalEmbedding`, Haystack has `SIEImageEmbedder`. Others: use SDK |

### Sparse Embeddings

The following integrations provide sparse embedding adapters for hybrid search:

```python
# LangChain: works with PineconeHybridSearchRetriever.
# One text gives {"indices", "values"}, a list of texts gives a list of them.
from sie_langchain import SIESparseEncoder
sparse_encoder = SIESparseEncoder(model="BAAI/bge-m3")

# LlamaIndex
from sie_llamaindex import SIESparseEmbeddingFunction
sparse_fn = SIESparseEmbeddingFunction(model_name="BAAI/bge-m3")

# Haystack
from sie_haystack import SIESparseTextEmbedder
sparse_embedder = SIESparseTextEmbedder(model="BAAI/bge-m3")

# DSPy, CrewAI
from sie_dspy import SIESparseEmbedder  # or sie_crewai
sparse_embedder = SIESparseEmbedder(model="BAAI/bge-m3")

# Chroma (Cloud only)
from sie_chroma import SIESparseEmbeddingFunction
sparse_fn = SIESparseEmbeddingFunction(model="BAAI/bge-m3")
```

### Multimodal Embeddings

Frameworks with native multimodal support have dedicated classes:

```python
# LlamaIndex — plugs into MultiModalVectorStoreIndex and other LlamaIndex multimodal pipelines
from sie_llamaindex import SIEMultiModalEmbedding
embed_model = SIEMultiModalEmbedding(model_name="openai/clip-vit-large-patch14")
image_embedding = embed_model.get_image_embedding("photo.jpg")

# Haystack — plugs into Haystack pipeline graphs
from sie_haystack import SIEImageEmbedder
embedder = SIEImageEmbedder(model="openai/clip-vit-large-patch14")
result = embedder.run(images=["photo.jpg"])
```

For frameworks without multimodal interfaces (LangChain, Chroma, etc.), use the SDK directly:

```python
from sie_sdk import SIEClient
from sie_sdk.types import Item

client = SIEClient("http://localhost:8080")
result = client.encode("openai/clip-vit-large-patch14", Item(images=["photo.jpg"]))
```

### Multivector/ColBERT (SDK Directly)

For ColBERT-style late interaction retrieval, use the SDK with a vector DB that supports multi-vector:

```python
from sie_sdk import SIEClient
from sie_sdk.types import Item
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, MultiVectorComparator, MultiVectorConfig, PointStruct, VectorParams

sie = SIEClient("http://localhost:8080")
qdrant = QdrantClient("http://localhost:6333")

# Create collection with multi-vector support
qdrant.create_collection(
    collection_name="docs",
    vectors_config={
        "colbert": VectorParams(
            size=128,
            distance=Distance.COSINE,
            multivector_config=MultiVectorConfig(comparator=MultiVectorComparator.MAX_SIM)
        )
    }
)

# Index documents
documents = ["Machine learning learns from data.", "The weather is sunny."]
doc_results = sie.encode(
    "jinaai/jina-colbert-v2",
    [Item(text=doc) for doc in documents],
    output_types=["multivector"],
)
qdrant.upsert("docs", points=[
    PointStruct(id=i, vector={"colbert": r["multivector"].tolist()})
    for i, r in enumerate(doc_results)
])

# Query with MaxSim
query_result = sie.encode(
    "jinaai/jina-colbert-v2",
    Item(text="What is machine learning?"),
    output_types=["multivector"],
    options={"is_query": True},
)
results = qdrant.query_points("docs", query=query_result["multivector"].tolist(), using="colbert", limit=10)
```

**Note:** For ColBERT **reranking** (not retrieval), use the framework rerankers with a ColBERT model name - the `score()` API handles encoding + MaxSim internally:

```python
# LangChain
from langchain_core.documents import Document
from sie_langchain import SIEReranker

documents = [Document(page_content="ML learns from data."), Document(page_content="The weather is sunny.")]
reranker = SIEReranker(model="jinaai/jina-colbert-v2")
reranked = reranker.compress_documents(documents, "What is machine learning?")
```

### Multimodal/Images (SDK Directly)

For CLIP, SigLIP, ColPali image embeddings:

```python
from sie_sdk import SIEClient
from sie_sdk.types import Item
from PIL import Image

client = SIEClient("http://localhost:8080")

# Text-to-image search
text_emb = client.encode("openai/clip-vit-large-patch14", Item(text="a cat on a windowsill"))

# Image embedding
image = Image.open("photo.jpg")
image_emb = client.encode("openai/clip-vit-large-patch14", Item(images=[image]))

# Visual document retrieval with ColPali
page_image = Image.open("document_page.png")
page_emb = client.encode("vidore/colpali-v1.3-hf", Item(images=[page_image]), output_types=["multivector"])
```

**Supported vector databases for multi-vector:**

- [Qdrant](https://qdrant.tech/documentation/concepts/vectors/) (v1.10+) - Native MaxSim via `MultiVectorConfig`
- [Weaviate](https://weaviate.io/developers/weaviate/config-refs/schema/multi-vector) (v1.29+) - Multi-vector embeddings GA
- [Vespa](https://docs.vespa.ai/) - Native late interaction support

## Release Process

Each integration is versioned and released independently:

1. Update version in `pyproject.toml`
2. Create release commit
3. Tag with `sie-myframework-vX.Y.Z`
4. GitHub Actions publishes to PyPI

## Contributing

For integration-specific contributions:

1. Follow the framework's conventions and best practices
2. Ensure compatibility with the framework's latest stable version
3. Add both unit and integration tests
4. Update this README if adding a new integration
