<!-- markdownlint-disable MD024 -->
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.2.0] - 2026-12-18

### Added

- `ZeusDBVectorStore.from_persist_dir` loads an index that `StorageContext.persist` saved.
- `get_nodes` and `aget_nodes` return nodes by id, by filter, or all of them.

### Changed

- Requires `zeusdb>=0.3.0,<0.4.0` and `llama-index-core>=0.14.6,<0.15`, and supports Python 3.10 to 3.15.
- Relevance scores are higher for closer matches in every distance metric. Under `cosine` the score is the cosine similarity, under `dot` the inner product, and under `l2` and `l1` it is `1 / (1 + distance)`. If you set a similarity cutoff, set it again for these scores.
- The store keeps each node's content, so a query returns nodes and `VectorStoreIndex.from_vector_store` loads an index from the store alone.
- Adding nodes raises `ValueError` before anything is stored where a node has no embedding, two nodes share an id, or metadata holds a value ZeusDB does not store, naming the node, the key and the type.
- Adding nodes raises `ValueError` where ZeusDB refuses a node, stating how many nodes it stored and giving each of its reasons.
- `MetadataFilters` combine with `AND`, `OR` and `NOT` and nest, and select the nodes LlamaIndex's `SimpleVectorStore` selects. `NE` and `NIN` match a node that lacks the key.
- `IS_EMPTY` matches a missing key, `None`, an empty string and an empty list, and `TEXT_MATCH` matches a case-sensitive substring of a string value.
- A filter ZeusDB cannot evaluate raises `ValueError` naming it, such as `TEXT_MATCH_INSENSITIVE`, a range on a value that is not a number, or a value of `None` outside `IS_EMPTY`.
- A query's `doc_ids` and `node_ids` restrict the search to those documents and nodes.
- `delete(ref_doc_id)` and `delete_nodes` with filters remove the matching nodes, so `delete_ref_doc`, `update_ref_doc`, `refresh_ref_docs` and `IngestionPipeline` upserts remove a document's nodes.
- The store reads its distance metric from the index it holds, accepts `cosine`, `dot`, `l2` and `l1` with the aliases `euclidean` and `manhattan`, and raises `ValueError` for any other name or for a `distance` that disagrees with the index.
- Query modes other than `DEFAULT` and `MMR` raise `ValueError`, a query with no embedding raises `ValueError`, and `similarity_top_k` sizes a dense search.
- MMR takes a list, a tuple or an array as the query, returns at most `similarity_top_k` nodes, and scores them as a plain search does.
- `save_index`, `get_vector_count`, `get_zeusdb_stats`, `info` and the quantization getters raise ZeusDB's error with its reason, and `save_index` returns `True` once the index is saved.
- An operation that fails logs one record, and no log record holds a vector.
- `class_name()` returns `ZeusDBVectorStore`.

### Removed

- The `dev` extra. The development tools form a `dev` dependency group, which the published package does not carry.

---

## [0.1.4] - 2025-10-30

### Changed

- Standardized code formatting and import structure to fully match llama-index core repository style.
- Added Ruff isort configuration for consistent import grouping and section ordering.
- Verified compliance with Black and Ruff format checks across all ZeusDB vector store modules and examples.

---

## [0.1.3] - 2025-10-28

### Added

- Added `.venv` to the `mypy` exclude list to improve compatibility with local development environments.

### Changed

- Bumped `llama-index-core` to `>=0.14.6` to match the latest LlamaIndex release (Oct 26, 2025).
- Updated `llama-index-llms-openai` development dependency to `>=0.6.6`.
- Updated `pyproject.toml` build includes for proper source distribution packaging (relative paths under `[tool.hatch.build.targets.sdist]`).

---

## [0.1.2] - 2025-10-16

### Changed

- **Async API naming**: Renamed `aadd()` to `async_add()` to align with LlamaIndex standard async method naming conventions. The adapter now uses the official LlamaIndex async API (`async_add`, `aquery`, `adelete`, `adelete_nodes`, `aclear`) for consistency across the ecosystem.
- Updated async examples to use standard LlamaIndex async method names instead of custom aliases.
- Updated documentation strings to reference `async_add()` instead of `aadd()`.

---

## [0.1.1] - 2025-10-14

### Added

- Delete examples - Added `examples/delete_records_examples.py` demonstrating supported deletion operations and workarounds.
- Test coverage - Added tests for ID-based deletion and proper error handling for unsupported operations.
- Addeed Product **Quantization (PQ) support** - Full support for memory-efficient vector compression with automatic training
- **Persistence Support**: Complete save/load functionality for ZeusDB indexes
  - Save indexes to disk with `save_index(path)`
  - Load indexes from disk with `load_index(path)`
  - Preserves vectors, metadata, HNSW graph structure, and quantization configuration
  - Directory-based format (.zdb) with JSON metadata and binary data files
  - Cross-platform compatibility for sharing indexes between systems
  - Added comprehensive persistence examples (`examples/persistence_examples.py`)
- **Async Support**: Full asynchronous operation support for non-blocking workflows
  - `aadd()` - Add nodes asynchronously
  - `aquery()` - Query asynchronously  
  - `adelete_nodes()` - Delete nodes by IDs asynchronously
  - Thread-offloaded async wrappers using `asyncio.to_thread()`
- **MMR (Maximal Marginal Relevance) Search**: Diversity-focused retrieval for comprehensive results
  - Balance relevance and diversity with `mmr_lambda` parameter (0.0-1.0)
  - Control candidate pool size with `fetch_k` parameter
  - Prevents redundant/similar results in search responses
  - Perfect for RAG applications, research, and multi-perspective retrieval
- Added comprehensive async examples (`examples/async_examples.py`)
- Added MMR examples (`examples/mmr_examples.py`)

### Changed

- Filter format alignment — Updated _filters_to_zeusdb() to produce a flat dictionary with implicit AND (e.g., { "key": value, "other": { "op": value } }) instead of a nested {"and": [...]} structure, matching the Rust implementation.
- Test infrastructure — Updated _match_filter() in the test fake from the nested format to the flat format to reflect production behavior.

### Fixed

- Filter translation for metadata queries - _filters_to_zeusdb() now emits the flat format expected by the ZeusDB backend. Single filters and AND combinations are handled correctly. The previous nested format could cause filtered queries to return zero results.
- Deletion behavior - Correctly implemented ID-based deletion using `remove_point()`. Delete operations now properly remove vectors from the index and update vector counts.

---

## [0.1.0] - 2025-09-19

### Added

- Initial release of ZeusDB vector database integration for LlamaIndex.
- Support for connecting LlamaIndex’s RAG framework with ZeusDB for high-performance retrieval.
- Trusted Publishing workflow for PyPI releases via GitHub Actions.
- Build validation workflow to check distributions without publishing.
- Documentation updates including project description and setup instructions.

---
