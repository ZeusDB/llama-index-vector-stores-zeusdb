# LlamaIndex ZeusDB Integration

ZeusDB vector database integration for LlamaIndex. Connect LlamaIndex's RAG framework with high-performance, enterprise-grade vector database.

## Features

- **Production Ready**: Built for enterprise-scale RAG applications
- **Persistence**: Save an index to a folder, load it in another session, or persist it with LlamaIndex's `StorageContext`
- **Metadata Filtering**: LlamaIndex's `MetadataFilters`, combined with `AND`, `OR` and `NOT`, and nested
- **MMR Support**: Maximal Marginal Relevance for diverse, non-redundant results
- **Quantization**: Product Quantization (PQ) for memory-efficient vector storage
- **Async Support**: Async methods for non-blocking operations (`async_add`, `aquery`, `adelete`, `adelete_nodes`, `aget_nodes`, `aclear`)
- **Node Content**: The store keeps each node's text and metadata, so an index loads from the store alone
- **Document Management**: Delete, update and refresh documents with `delete_ref_doc`, `update_ref_doc` and `refresh_ref_docs`, and run an `IngestionPipeline` again on changed documents

## Installation

```bash
pip install llama-index-vector-stores-zeusdb
```

## Quick Start

```python
from llama_index.core import VectorStoreIndex, Document, StorageContext
from llama_index.vector_stores.zeusdb import ZeusDBVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core import Settings

# Set up embedding model and LLM
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
Settings.llm = OpenAI(model="gpt-5")

# Create ZeusDB vector store
vector_store = ZeusDBVectorStore(
    dim=1536,  # OpenAI embedding dimension
    distance="cosine",
    index_type="hnsw"
)

# Create storage context
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# Create documents
documents = [
    Document(text="ZeusDB is a high-performance vector database."),
    Document(text="LlamaIndex provides RAG capabilities."),
    Document(text="Vector search enables semantic similarity.")
]

# Create index and store documents
index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context
)

# Query the index
query_engine = index.as_query_engine()
response = query_engine.query("What is ZeusDB?")
print(response)
```

## Advanced Features

### Scores

Each result's score is higher for a closer match. Under `cosine` the score is the cosine similarity, under `dot` the inner product, and under `l2` and `l1` it is `1 / (1 + distance)`. A result whose distance is not finite scores lowest.

### Persistence

Save an index to a folder and load it in another session:

```python
# Save the index to a folder
vector_store.save_index("my_index.zdb")

# Load it, and query it through LlamaIndex
loaded_store = ZeusDBVectorStore.load_index("my_index.zdb")
loaded_index = VectorStoreIndex.from_vector_store(loaded_store)
```

`StorageContext.persist` saves the index beside LlamaIndex's own files, and `from_persist_dir` loads it again:

```python
index.storage_context.persist(persist_dir="./storage")

persisted_store = ZeusDBVectorStore.from_persist_dir("./storage")
persisted_index = VectorStoreIndex.from_vector_store(persisted_store)
```

A save raises an error where the path holds a file, or a folder of other files, and leaves the path as it was. Each save also writes a lock file, `<path>.zdblock`, beside the folder. An index saved with zeusdb 0.3.0 or later opens with zeusdb 0.3.0 or later.

### MMR Search

Balance relevance and diversity for comprehensive results:

```python
from llama_index.core import Settings
from llama_index.core.vector_stores.types import VectorStoreQuery

# Query with MMR for diverse results
query_embedding = Settings.embed_model.get_query_embedding("your query")
results = vector_store.query(
    VectorStoreQuery(query_embedding=query_embedding, similarity_top_k=5),
    mmr=True,
    fetch_k=20,
    mmr_lambda=0.7  # 0.0=max diversity, 1.0=pure relevance
)

# Note: MMR automatically enables return_vector=True for diversity calculation
# results.nodes holds the nodes, and results.similarities their scores
```

### Quantization

Reduce memory usage with Product Quantization:

```python
quantized_store = ZeusDBVectorStore(
    dim=1536,
    distance="cosine",
    quantization_config={
        'type': 'pq',
        'subvectors': 128,
        'bits': 8,
        'training_size': 1000,
        'storage_mode': 'quantized_only'
    }
)
```

### Async Operations

Non-blocking operations for web servers and concurrent workflows:

```python
import asyncio

from llama_index.core import Settings
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery


async def main():
    embed_model = Settings.embed_model
    nodes = [
        TextNode(text=text, embedding=embed_model.get_text_embedding(text))
        for text in ["ZeusDB stores vectors.", "LlamaIndex retrieves context."]
    ]

    # Async add
    node_ids = await vector_store.async_add(nodes)

    # Async query
    query = VectorStoreQuery(
        query_embedding=embed_model.get_query_embedding("vectors"),
        similarity_top_k=2,
    )
    results = await vector_store.aquery(query)
    print(results.ids)

    # Async delete
    await vector_store.adelete_nodes(node_ids=node_ids)


asyncio.run(main())
```

### Metadata Filtering

Filter results by metadata:

```python
from llama_index.core.vector_stores.types import (
    MetadataFilters,
    FilterOperator,
    FilterCondition
)

# Create metadata filter
filters = MetadataFilters.from_dicts([
    {"key": "category", "value": "tech", "operator": FilterOperator.EQ},
    {"key": "year", "value": 2024, "operator": FilterOperator.GTE}
], condition=FilterCondition.AND)

# Query with filters
results = vector_store.query(
    VectorStoreQuery(
        query_embedding=query_embedding,
        similarity_top_k=5,
        filters=filters
    )
)
```

**Supported operators**: EQ, NE, GT, GTE, LT, LTE, IN, NIN, ANY, ALL, CONTAINS, TEXT_MATCH and IS_EMPTY. Filters combine with `FilterCondition.AND`, `OR` and `NOT`, and `MetadataFilters` nest.

Each filter selects the nodes LlamaIndex's `SimpleVectorStore` selects, except that a `bool` value never equals a number:

- `NE` and `NIN` match a node that lacks the key.
- `GT`, `GTE`, `LT` and `LTE` compare numbers.
- `TEXT_MATCH` matches a case-sensitive substring of a string value.
- `IS_EMPTY` matches a node that lacks the key, or holds `None`, an empty string or an empty list.

A filter ZeusDB cannot evaluate raises `ValueError` naming it, such as `TEXT_MATCH_INSENSITIVE`, a range on a value that is not a number, or a value of `None` with an operator other than `IS_EMPTY`.

A query's `doc_ids` and `node_ids` restrict a search to those documents and nodes.

### Adding Nodes

`add` and every LlamaIndex path that adds nodes raise `ValueError` before anything is stored where a node has no embedding, two nodes share an id, or metadata holds a value ZeusDB does not store. A metadata value is `None`, a `bool`, an `int`, a `float`, a `str`, a `list` or a `dict`. Where ZeusDB refuses a node, the error states how many nodes it stored and gives each of its reasons.

### Deleting Documents

Delete a document's nodes, or the nodes that match filters:

```python
from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters

# Delete a document's nodes
index.delete_ref_doc("doc_id_1")

# Delete the nodes that match filters
vector_store.delete_nodes(
    filters=MetadataFilters(filters=[MetadataFilter(key="category", value="archived")])
)
```

## Configuration

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dim` | Vector dimension | Required |
| `distance` | Distance metric (`cosine`, `dot`, `l2` or `euclidean`, `l1` or `manhattan`). A store given an index reads the index's metric | `cosine` |
| `index_type` | Index type (`hnsw`) | `hnsw` |
| `m` | HNSW connectivity parameter | Chosen by ZeusDB from `expected_size` |
| `ef_construction` | HNSW build-time search depth | 200 |
| `expected_size` | Expected number of vectors | 10000 |
| `quantization_config` | PQ quantization settings | None |

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
