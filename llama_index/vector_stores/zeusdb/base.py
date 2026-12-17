# llama_index/vector_stores/zeusdb/base.py

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import math
import os
import sys
from typing import Any

from llama_index.core.schema import BaseNode, ImageNode, IndexNode
from llama_index.core.vector_stores.simple import DEFAULT_VECTOR_STORE, NAMESPACE_SEP
from llama_index.core.vector_stores.types import (
    DEFAULT_PERSIST_DIR,
    DEFAULT_PERSIST_FNAME,
    BasePydanticVectorStore,
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
    VectorStoreQueryResult,
)
from llama_index.core.vector_stores.utils import (
    metadata_dict_to_node,
    node_to_metadata_dict,
)
from zeusdb import VectorDatabase  # type: ignore[attr-defined]
from zeusdb.logging_config import get_logger, operation_context

logger = get_logger("llamaindex_zeusdb")

# -------------------------
# Distance metrics and scores
# -------------------------

_SPACES = {
    "cosine": "cosine",
    "dot": "dot",
    "l2": "l2",
    "euclidean": "l2",
    "l1": "l1",
    "manhattan": "l1",
}
_SIMILARITY_SPACES = ("cosine", "dot")
_MAX_EF_SEARCH = 131_072


def _requested_space(distance: str | None, space: str | None) -> str | None:
    """
    Return the metric that `distance` and `space` name, or None for neither.

    Raises:
        ValueError: Where either names no metric ZeusDB offers, or the two
            name different metrics.
    """
    named = set()
    for given in (distance, space):
        if given is None:
            continue
        metric = _SPACES.get(str(given).lower())
        if metric is None:
            raise ValueError(
                f"Unknown distance {given!r}. ZeusDBVectorStore accepts cosine, "
                "dot, l2 or euclidean, and l1 or manhattan."
            )
        named.add(metric)
    if len(named) > 1:
        raise ValueError(
            f"distance {distance!r} and space {space!r} name different metrics."
        )
    return named.pop() if named else None


def _score(distance: float, space: str) -> float:
    """
    Score a ZeusDB distance so that a closer match scores higher.

    Under cosine the score is the cosine similarity, and under dot the inner
    product, each being 1 minus the distance. Under l2 and l1 it is
    1 / (1 + distance). A distance that is not finite scores lowest, being the
    least finite float under cosine and dot, and 0 under l2 and l1.
    """
    if space in _SIMILARITY_SPACES:
        return 1.0 - distance if math.isfinite(distance) else -sys.float_info.max
    return 1.0 / (1.0 + distance) if math.isfinite(distance) else 0.0


# -------------------------
# Metadata ZeusDB stores
# -------------------------

_METADATA_MAX_LEVEL = 128
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_METADATA_TYPES = (
    "A metadata value is None, a bool, an int, a float, a str, a list or a dict."
)
_STORED_NOTHING = "This call stored no nodes."


def _type_name(value: Any) -> str:
    kind = type(value)
    if kind.__module__ == "builtins":
        return kind.__name__
    return f"{kind.__module__}.{kind.__qualname__}"


def _encodes_as_utf8(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _refused_metadata_value(
    value: Any, path: list[str], level: int
) -> tuple[str, list[str], str] | None:
    """
    Find a value in metadata that ZeusDB does not store as given.

    Args:
        value: The value to check, with every list and dict inside it.
        path: The keys and items that lead to the value.
        level: How deep the value lies, where the metadata dict is level 1.

    Returns:
        None where ZeusDB stores the value as given. Otherwise what the value
        holds, the path to it and the rule it does not meet.
    """
    if level > _METADATA_MAX_LEVEL:
        return (
            f"lists and dicts nested deeper than {_METADATA_MAX_LEVEL} levels",
            path[:1],
            f"Metadata nests lists and dicts at most {_METADATA_MAX_LEVEL} "
            "levels deep.",
        )
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        if _encodes_as_utf8(value):
            return None
        return (
            "a str with a lone surrogate",
            path,
            "A metadata str holds no lone surrogate.",
        )
    if isinstance(value, int):
        if _INT64_MIN <= value <= _INT64_MAX:
            return None
        return (
            "an int outside the range from -2**63 to 2**63 - 1",
            path,
            "Give such an int as a str.",
        )
    if isinstance(value, float):
        if math.isfinite(value):
            return None
        return ("a float that is not finite", path, "Give None or a str in its place.")
    if isinstance(value, list):
        for index, item in enumerate(value):
            found = _refused_metadata_value(item, [*path, f"item {index}"], level + 1)
            if found is not None:
                return found
        return None
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                return (
                    f"a key of type {_type_name(key)}",
                    path,
                    "A metadata key is a str.",
                )
            if not _encodes_as_utf8(key):
                return (
                    "a key with a lone surrogate",
                    path,
                    "A metadata key holds no lone surrogate.",
                )
            found = _refused_metadata_value(item, [*path, f"key {key!r}"], level + 1)
            if found is not None:
                return found
        return None
    return (f"a value of type {_type_name(value)}", path, _METADATA_TYPES)


# -------------------------
# Filters
# -------------------------

_RANGE_OPERATORS = {
    FilterOperator.GT: "gt",
    FilterOperator.GTE: "gte",
    FilterOperator.LT: "lt",
    FilterOperator.LTE: "lte",
}
_LIST_OPERATORS = (
    FilterOperator.IN,
    FilterOperator.NIN,
    FilterOperator.ANY,
    FilterOperator.ALL,
)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _missing_or_null(key: str) -> list[dict[str, Any]]:
    return [{key: {"is_missing": True}}, {key: {"is_null": True}}]


def _translate_filter(f: MetadataFilter) -> dict[str, Any]:
    """
    Translate one LlamaIndex filter into ZeusDB's filter language.

    Raises:
        ValueError: Where ZeusDB cannot evaluate the filter as LlamaIndex does.
    """
    key, operator, value = f.key, f.operator, f.value
    if operator == FilterOperator.IS_EMPTY:
        return {"$or": [*_missing_or_null(key), {key: {"eq": ""}}, {key: {"eq": []}}]}
    if operator == FilterOperator.TEXT_MATCH_INSENSITIVE:
        raise ValueError(
            f"The filter on key {key!r} uses TEXT_MATCH_INSENSITIVE, and ZeusDB "
            "has no case-insensitive text match. Store a lowercase copy of the "
            "value and filter it with TEXT_MATCH."
        )
    if value is None:
        raise ValueError(
            f"The filter on key {key!r} uses {operator.name} with the value None. "
            "Use IS_EMPTY to match a missing or empty value."
        )
    if operator == FilterOperator.EQ:
        return {key: {"eq": value}}
    if operator == FilterOperator.NE:
        return {"$or": [{key: {"ne": value}}, *_missing_or_null(key)]}
    if operator in _RANGE_OPERATORS:
        if not _is_number(value):
            raise ValueError(
                f"The filter on key {key!r} uses {operator.name}, which compares "
                f"numbers, with a value of type {_type_name(value)}."
            )
        return {key: {_RANGE_OPERATORS[operator]: value}}
    if operator in _LIST_OPERATORS:
        if not isinstance(value, list):
            raise ValueError(
                f"The filter on key {key!r} uses {operator.name}, which takes a "
                f"list of values, with a value of type {_type_name(value)}."
            )
        if operator == FilterOperator.IN:
            return {key: {"in": value}}
        if operator == FilterOperator.NIN:
            return {"$or": [{key: {"nin": value}}, *_missing_or_null(key)]}
        if operator == FilterOperator.ANY:
            return {"$or": [{key: {"contains": item}} for item in value]}
        if not value:
            return {key: {"exists": True, "is_null": False}}
        return {"$and": [{key: {"contains": item}} for item in value]}
    if operator == FilterOperator.CONTAINS:
        return {key: {"contains": value}}
    if operator == FilterOperator.TEXT_MATCH:
        if not isinstance(value, str):
            raise ValueError(
                f"The filter on key {key!r} uses TEXT_MATCH, which matches text, "
                f"with a value of type {_type_name(value)}."
            )
        return {key: {"contains": value, "startswith": ""}}
    raise ValueError(
        f"The filter on key {key!r} uses an unknown operator {operator!r}."
    )


def _translate_group(filters: MetadataFilters) -> dict[str, Any]:
    parts = [
        _translate_group(f) if isinstance(f, MetadataFilters) else _translate_filter(f)
        for f in filters.filters
    ]
    condition = filters.condition or FilterCondition.AND
    if condition == FilterCondition.NOT:
        return {"$not": {"$or": parts}}
    if not parts:
        return {"$and": []}
    if len(parts) == 1:
        return parts[0]
    if condition == FilterCondition.OR:
        return {"$or": parts}
    return {"$and": parts}


def _filters_to_zeusdb(filters: MetadataFilters | None) -> dict[str, Any] | None:
    """
    Translate LlamaIndex MetadataFilters into ZeusDB's filter language.

    AND, OR and NOT become $and, $or and $not over $or, and nested filters
    nest. An empty list of filters matches every node, so it gives None.

    Raises:
        ValueError: Where ZeusDB cannot evaluate a filter as LlamaIndex does.
    """
    if filters is None or not filters.filters:
        return None
    return _translate_group(filters)


# -------------------------
# MMR helpers (opt-in only)
# -------------------------


def _coerce_vector(vector: Any) -> list[float]:
    tolist = getattr(vector, "tolist", None)
    values = tolist() if callable(tolist) else vector
    return [float(x) for x in values]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: list[float]) -> float:
    return max(1e-12, sum(x * x for x in a) ** 0.5)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    return _dot(a, b) / (_norm(a) * _norm(b))


def _mmr_select(
    query_vec: list[float],
    cand_vecs: list[list[float]],
    k: int,
    lamb: float,
    precomputed_qs: list[float] | None = None,
) -> list[int]:
    """
    Greedy Maximal Marginal Relevance.
    Returns indices of the selected candidates.
    """
    n = len(cand_vecs)
    if n == 0 or k <= 0:
        return []

    rel = precomputed_qs or [_cosine_sim(query_vec, v) for v in cand_vecs]
    selected: list[int] = []
    remaining = set(range(n))

    # seed: most relevant
    first = max(remaining, key=lambda i: rel[i])
    selected.append(first)
    remaining.remove(first)

    while len(selected) < min(k, n) and remaining:

        def score(i: int) -> float:
            # diversity term = max sim to any already-selected
            max_div = max(_cosine_sim(cand_vecs[i], cand_vecs[j]) for j in selected)
            return lamb * rel[i] - (1.0 - lamb) * max_div

        nxt = max(remaining, key=score)
        selected.append(nxt)
        remaining.remove(nxt)

    return selected


# -------------------------
# ZeusDB Vector Store
# -------------------------

_SIDE_NODE_TYPES = (IndexNode.class_name(), ImageNode.class_name())
_LIST_PAGE = 1000


class ZeusDBVectorStore(BasePydanticVectorStore):
    """
    LlamaIndex VectorStore backed by ZeusDB (via the `zeusdb` umbrella package).

    Behaviors:
      - Expects nodes with precomputed embeddings.
      - Keeps each node's content and metadata in its record (stores_text=True),
        so a query returns nodes and an index loads from the store alone.
      - Scores each result higher for a closer match: the cosine similarity
        under cosine, the inner product under dot, and 1 / (1 + distance)
        under l2 and l1.
      - Translates LlamaIndex MetadataFilters, with AND, OR, NOT and nesting,
        to ZeusDB filters, and deletes nodes by document or by filter.
      - Supports opt-in MMR when the caller requests it.
      - Provides async wrappers via thread offload.
    """

    stores_text: bool = True
    is_embedding_query: bool = True

    def __init__(
        self,
        *,
        dim: int | None = None,  # Optional if using existing index
        distance: str | None = None,
        index_type: str = "hnsw",
        index_name: str = "default",
        quantization_config: dict[str, Any] | None = None,
        # ZeusDB tuning params (optional)
        m: int | None = None,
        ef_construction: int | None = None,
        expected_size: int | None = None,
        # Pre-existing ZeusDB index (optional)
        zeusdb_index: Any | None = None,
        # Extra kwargs forwarded to VectorDatabase.create()
        **kwargs: Any,
    ) -> None:
        """
        Create a store on a new ZeusDB index, or on the index `zeusdb_index` gives.

        `distance` names the metric: cosine, dot, l2 or euclidean, or l1 or
        manhattan. A new index takes cosine where it is not given. A store
        given an index reads the index's metric.

        Raises:
            ValueError: Where `distance` names no metric ZeusDB offers, where
                it disagrees with a `space` keyword or with the index's
                metric, or where `dim` is missing for a new index.
        """
        super().__init__(stores_text=True)
        requested = _requested_space(distance, kwargs.pop("space", None))
        self._index_name = index_name

        if zeusdb_index is not None:
            self._index = zeusdb_index
        else:
            if dim is None:
                raise ValueError("dim is required when not providing zeusdb_index")
            create_kwargs: dict[str, Any] = {
                "index_type": index_type,
                "dim": dim,
                "space": requested or "cosine",
            }
            if quantization_config is not None:
                create_kwargs["quantization_config"] = quantization_config
            if m is not None:
                create_kwargs["m"] = m
            if ef_construction is not None:
                create_kwargs["ef_construction"] = ef_construction
            if expected_size is not None:
                create_kwargs["expected_size"] = expected_size
            create_kwargs.update(kwargs)
            with operation_context("create_index", space=create_kwargs["space"]):
                self._index = VectorDatabase().create(**create_kwargs)

        space = str(self._index.space).lower()
        if space not in _SPACES.values():
            raise ValueError(
                f"The index reports the distance metric {space!r}. ZeusDB offers "
                "cosine, dot, l2 and l1."
            )
        if requested is not None and requested != space:
            raise ValueError(
                f"The distance {requested!r} disagrees with the index's metric "
                f"{space!r}. Leave distance out to take the index's metric."
            )
        self._space = space

    @classmethod
    def class_name(cls) -> str:
        return "ZeusDBVectorStore"

    # ---- BasePydanticVectorStore API ----

    @property
    def client(self) -> Any:
        return self._index

    def add(self, nodes: Sequence[BaseNode], **kwargs: Any) -> list[str]:
        """
        Add nodes with their embeddings, content and metadata to ZeusDB.

        Each id passes through `str()`. `overwrite`, True by default, replaces
        a record that holds the same id.

        Returns:
            The id of each node, once ZeusDB stores them all.

        Raises:
            ValueError: Before anything is stored, where a node has no
                embedding, two nodes share an id, metadata holds a value
                ZeusDB does not store, or LlamaIndex cannot write a node as
                JSON. Also where ZeusDB refuses a node, stating how many nodes
                it stored and quoting each of its reasons.
        """
        ids, vectors, metadatas = self._records(nodes)
        if not ids:
            return []

        with operation_context("add_vectors", requested=len(ids)):
            result = self._index.add(
                {"ids": ids, "vectors": vectors, "metadatas": metadatas},
                overwrite=kwargs.get("overwrite", True),
            )

        reasons = [str(error) for error in result.errors]
        refused = max(int(result.total_errors), len(reasons))
        if refused:
            message = (
                f"ZeusDB stored {result.total_inserted} of {len(ids)} nodes and "
                f"refused {refused}."
            )
            raise ValueError("\n".join([message, *reasons]))
        return ids

    def _records(
        self, nodes: Sequence[BaseNode]
    ) -> tuple[list[str], list[list[float]], list[dict[str, Any]]]:
        """
        Return the id, vector and record metadata of each node.

        Raises:
            ValueError: Where a node has no embedding, two nodes share an id,
                metadata holds a value ZeusDB does not store, or LlamaIndex
                cannot write a node as JSON.
        """
        ids: list[str] = []
        vectors: list[list[float]] = []
        metadatas: list[dict[str, Any]] = []
        first_index: dict[str, int] = {}
        for index, node in enumerate(nodes):
            node_id = str(node.node_id)
            where = f"node {index}, id {node_id!r},"
            if node.embedding is None:
                raise ValueError(
                    f"The embedding of {where} is missing. Embed the node before "
                    f"adding it. {_STORED_NOTHING}"
                )
            if node_id in first_index:
                raise ValueError(
                    f"Nodes {first_index[node_id]} and {index} share the id "
                    f"{node_id!r}. Each node in one call needs its own id. "
                    f"{_STORED_NOTHING}"
                )
            first_index[node_id] = index

            refused = _refused_metadata_value(node.metadata, [], 1)
            if refused is not None:
                held, path, rule = refused
                place = f" at {', '.join(path)}" if path else ""
                raise ValueError(
                    f"The metadata of {where} holds {held}{place}. {rule} "
                    f"{_STORED_NOTHING}"
                )
            try:
                metadata = node_to_metadata_dict(
                    node, remove_text=False, flat_metadata=False
                )
            except ValueError as e:
                raise ValueError(
                    f"LlamaIndex cannot write {where} as JSON: {e}. {_STORED_NOTHING}"
                ) from e
            if not _encodes_as_utf8(metadata["_node_content"]):
                raise ValueError(
                    f"The content of {where} holds a lone surrogate, which ZeusDB "
                    f"does not store. {_STORED_NOTHING}"
                )
            metadata["node_id"] = node_id

            ids.append(node_id)
            vectors.append([float(x) for x in node.embedding])
            metadatas.append(metadata)
        return ids, vectors, metadatas

    # -------------------------
    # Deletion & maintenance
    # -------------------------

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        """
        Delete every node of the document `ref_doc_id`.

        An error ZeusDB raises reaches the caller with its reason.
        """
        with operation_context("delete", ref_doc_id=str(ref_doc_id)):
            self._index.remove_where({"ref_doc_id": str(ref_doc_id)})

    def delete_nodes(
        self,
        node_ids: list[str] | None = None,
        filters: MetadataFilters | None = None,
        **delete_kwargs: Any,
    ) -> None:
        """
        Delete nodes by id, by metadata filters, or by both.

        Each id passes through `str()`, and an id ZeusDB does not hold is
        skipped. Given both, only the listed nodes that match the filters go.

        Raises:
            ValueError: Where neither `node_ids` nor a filter is given, or a
                filter ZeusDB cannot evaluate as LlamaIndex does.
        """
        where = _filters_to_zeusdb(filters)
        if node_ids is None and where is None:
            raise ValueError(
                "delete_nodes needs node_ids, filters or both. Call clear() to "
                "remove every node."
            )
        ids = None if node_ids is None else [str(node_id) for node_id in node_ids]

        with operation_context("delete_nodes", by_ids=ids is not None):
            if ids is not None and where is not None:
                if ids:
                    self._index.remove_where(
                        {"$and": [{"node_id": {"in": ids}}, where]}
                    )
            elif ids is not None:
                self._index.remove_points(ids)
            else:
                self._index.remove_where(where)

    def clear(self) -> None:
        """Remove every node from the index, keeping its configuration."""
        with operation_context("clear_index"):
            self._index.clear()

    def get_nodes(
        self,
        node_ids: list[str] | None = None,
        filters: MetadataFilters | None = None,
    ) -> list[BaseNode]:
        """
        Return nodes by id, by metadata filters, by both, or all of them.

        Each id passes through `str()`, and an id ZeusDB does not hold is
        skipped.

        Raises:
            ValueError: Where a record holds no node content, or a filter
                ZeusDB cannot evaluate as LlamaIndex does.
            RuntimeError: Where ZeusDB's search returns fewer nodes than it
                counts for the filters.
        """
        where = _filters_to_zeusdb(filters)
        if node_ids is not None:
            ids = [str(node_id) for node_id in node_ids]
            if not ids:
                return []
            if where is None:
                records = self._index.get_records(ids, return_vector=False)
                return [self._node(r["id"], r["metadata"]) for r in records]
            where = {"$and": [{"node_id": {"in": ids}}, where]}

        if where is None:
            return [self._node(i, metadata) for i, metadata in self._every_record()]

        count = self._index.count(where)
        if count == 0:
            return []
        probe = [1.0] + [0.0] * (int(self._index.dim) - 1)
        hits = self._index.search(
            vector=probe,
            filter=where,
            top_k=count,
            ef_search=min(max(2 * count, 100), _MAX_EF_SEARCH),
        )
        if len(hits) < count:
            raise RuntimeError(
                f"ZeusDB counted {count} nodes that match the filters, and its "
                f"search returned {len(hits)}. Pass node_ids, or narrow the filters."
            )
        return [self._node(h["id"], h["metadata"]) for h in hits]

    def _every_record(self) -> list[tuple[str, dict[str, Any]]]:
        records: list[tuple[str, dict[str, Any]]] = []
        after = None
        while True:
            page = self._index.list(number=_LIST_PAGE, after=after)
            records.extend(page)
            if len(page) < _LIST_PAGE:
                return records
            after = page[-1][0]

    @staticmethod
    def _node(record_id: str, metadata: dict[str, Any]) -> BaseNode:
        if "_node_content" not in metadata:
            raise ValueError(
                f"The record {record_id!r} holds no node content. Add its node "
                "again to store its content."
            )
        return metadata_dict_to_node(metadata)

    # -------------------------
    # Query (with optional MMR)
    # -------------------------

    def query(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        """
        Execute a vector search against ZeusDB.

        Runs the query modes DEFAULT and MMR, sized by `similarity_top_k`, and
        returns the nodes with their ids and scores, where a closer match
        scores higher. A page of records that hold no node content returns
        ids and scores alone. `doc_ids` and `node_ids` restrict the search to
        those documents and nodes, apart from a list of index and image nodes
        alone, which leaves the text nodes in the search.

        Kwargs understood by this adapter:
            mmr (bool): Enable Maximal Marginal Relevance re-ranking. Default False.
            mmr_lambda (float): Trade-off [0..1]. 1=relevance, 0=diversity.
                Default 0.7 (or the provided `query.mmr_threshold`).
            fetch_k (int): Candidate pool when MMR is on. Default max(20, 4*k).
            ef_search (int): HNSW runtime search breadth; forwarded to ZeusDB.
            return_vector (bool): Ask backend to return raw vectors. Auto-enabled
                when MMR is requested.
            auto_fallback (bool): If results < k with no filters, retry once with
                a broader search. Default True.

        Raises:
            ValueError: For a query mode other than DEFAULT and MMR, a query
                with no embedding, a filter ZeusDB cannot evaluate as
                LlamaIndex does, or a page that mixes records with and without
                node content.
        """
        mode = VectorStoreQueryMode(query.mode)
        if mode not in (VectorStoreQueryMode.DEFAULT, VectorStoreQueryMode.MMR):
            raise ValueError(
                "ZeusDBVectorStore runs the query modes default and mmr, not "
                f"{mode.value}."
            )
        if query.query_embedding is None:
            raise ValueError("The query has no query_embedding.")
        vector = _coerce_vector(query.query_embedding)
        if not vector:
            raise ValueError("The query has no query_embedding.")

        k = int(query.similarity_top_k)
        want_mmr = (
            mode == VectorStoreQueryMode.MMR
            or bool(kwargs.get("mmr", False))
            or query.mmr_threshold is not None
        )
        fetch_k = max(int(kwargs.get("fetch_k", max(20, 4 * k))), k) if want_mmr else k
        default_lambda = 0.7 if query.mmr_threshold is None else query.mmr_threshold
        mmr_lambda = min(1.0, max(0.0, float(kwargs.get("mmr_lambda", default_lambda))))
        return_vector = want_mmr or bool(kwargs.get("return_vector", False))
        where = self._query_filter(query)

        search_kwargs: dict[str, Any] = {
            "vector": vector,
            "top_k": fetch_k,
            "return_vector": return_vector,
        }
        if where is not None:
            search_kwargs["filter"] = where
        if kwargs.get("ef_search") is not None:
            search_kwargs["ef_search"] = kwargs["ef_search"]

        with operation_context(
            "query",
            top_k=k,
            fetch_k=fetch_k,
            mmr=want_mmr,
            has_filter=where is not None,
        ):
            hits = self._index.search(**search_kwargs)
            if (
                len(hits) < k
                and where is None
                and kwargs.get("auto_fallback", True)
                and int(self._index.get_vector_count()) > len(hits)
            ):
                broader = self._index.search(
                    vector=vector,
                    top_k=fetch_k,
                    ef_search=min(max(500, 10 * fetch_k), _MAX_EF_SEARCH),
                    return_vector=return_vector,
                )
                if len(broader) > len(hits):
                    hits = broader

        if want_mmr:
            hits = self._mmr_order(vector, hits, k, mmr_lambda)
        return self._result(hits)

    def _query_filter(self, query: VectorStoreQuery) -> dict[str, Any] | None:
        parts = []
        where = _filters_to_zeusdb(query.filters)
        if where is not None:
            parts.append(where)
        if query.doc_ids:
            parts.append({"ref_doc_id": {"in": [str(i) for i in query.doc_ids]}})
        if query.node_ids:
            parts.append(self._node_scope([str(i) for i in query.node_ids]))
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else {"$and": parts}

    def _node_scope(self, ids: list[str]) -> dict[str, Any]:
        held = self._index.get_records(ids, return_vector=False)
        if held and all(
            r["metadata"].get("_node_type") in _SIDE_NODE_TYPES for r in held
        ):
            return {
                "$or": [
                    {"node_id": {"in": ids}},
                    {"$not": {"_node_type": {"in": list(_SIDE_NODE_TYPES)}}},
                ]
            }
        return {"node_id": {"in": ids}}

    def _mmr_order(
        self,
        query_vector: list[float],
        hits: list[dict[str, Any]],
        k: int,
        mmr_lambda: float,
    ) -> list[dict[str, Any]]:
        vectors = [hit.get("vector") for hit in hits]
        if any(v is None for v in vectors):
            logger.warning(
                "MMR needs the vector of every candidate, so the search order is kept",
                operation="query",
                candidates=len(hits),
            )
            return hits[:k]
        candidates = [[float(x) for x in v] for v in vectors if v is not None]
        selected = _mmr_select(query_vector, candidates, k=k, lamb=mmr_lambda)
        return [hits[i] for i in selected]

    def _result(self, hits: list[dict[str, Any]]) -> VectorStoreQueryResult:
        ids: list[str] = []
        scores: list[float] = []
        nodes: list[BaseNode] = []
        bare: list[str] = []
        for hit in hits:
            record_id = str(hit["id"])
            metadata = hit.get("metadata") or {}
            ids.append(record_id)
            scores.append(_score(float(hit["score"]), self._space))
            if "_node_content" in metadata:
                nodes.append(metadata_dict_to_node(metadata))
            else:
                bare.append(record_id)
        if bare and len(bare) < len(ids):
            raise ValueError(
                f"The records {', '.join(repr(i) for i in bare)} hold no node "
                "content, so this page cannot return a node for every hit. Add "
                "their nodes again to store their content."
            )
        return VectorStoreQueryResult(
            nodes=None if bare else nodes, similarities=scores, ids=ids
        )

    def persist(self, persist_path: str, fs: Any | None = None) -> None:
        """
        Save the index at `persist_path`, as `StorageContext.persist` asks.

        An error ZeusDB raises reaches the caller with its reason.
        """
        with operation_context("persist_index", path=persist_path):
            self._index.save(persist_path)

    # -------------------------
    # Async wrappers (thread offload)
    # -------------------------

    async def async_add(self, nodes: Sequence[BaseNode], **kwargs: Any) -> list[str]:
        """Thread-offloaded async variant of add()."""
        return await asyncio.to_thread(self.add, nodes, **kwargs)

    async def aquery(
        self, query: VectorStoreQuery, **kwargs: Any
    ) -> VectorStoreQueryResult:
        """Thread-offloaded async variant of query()."""
        return await asyncio.to_thread(self.query, query, **kwargs)

    async def adelete(self, ref_doc_id: str, **kwargs: Any) -> None:
        """Thread-offloaded async variant of delete()."""
        return await asyncio.to_thread(self.delete, ref_doc_id, **kwargs)

    async def adelete_nodes(
        self,
        node_ids: list[str] | None = None,
        filters: MetadataFilters | None = None,
        **kwargs: Any,
    ) -> None:
        """Thread-offloaded async variant of delete_nodes()."""
        return await asyncio.to_thread(self.delete_nodes, node_ids, filters, **kwargs)

    async def aget_nodes(
        self,
        node_ids: list[str] | None = None,
        filters: MetadataFilters | None = None,
    ) -> list[BaseNode]:
        """Thread-offloaded async variant of get_nodes()."""
        return await asyncio.to_thread(self.get_nodes, node_ids, filters)

    async def aclear(self) -> None:
        """Thread-offloaded async variant of clear()."""
        return await asyncio.to_thread(self.clear)

    # -------------------------
    # Factory methods and convenience utilities
    # -------------------------

    @classmethod
    def from_nodes(
        cls,
        nodes: list[BaseNode],
        *,
        dim: int | None = None,
        distance: str | None = None,
        index_type: str = "hnsw",
        **kwargs: Any,
    ) -> ZeusDBVectorStore:
        """Create ZeusDBVectorStore from nodes with embeddings."""
        if not nodes:
            raise ValueError("Cannot create store from empty nodes list")

        # Infer dimension from first node if not provided
        if dim is None:
            first_emb = nodes[0].embedding
            if first_emb is None:
                raise ValueError("First node has no embedding to infer dimension")
            dim = len(first_emb)

        store = cls(
            dim=dim,
            distance=distance,
            index_type=index_type,
            **kwargs,
        )
        store.add(nodes)
        return store

    @classmethod
    def load_index(
        cls,
        path: str,
        **kwargs: Any,
    ) -> ZeusDBVectorStore:
        """
        Load a ZeusDB index from disk.

        The store reads the index's metric, and a quantized index loads with
        its quantization active.

        An error ZeusDB raises for a path it cannot load reaches the caller
        with its reason.
        """
        with operation_context("load_index", path=path):
            zeusdb_index = VectorDatabase().load(path)
        return cls(zeusdb_index=zeusdb_index, **kwargs)

    @classmethod
    def from_persist_dir(
        cls,
        persist_dir: str = DEFAULT_PERSIST_DIR,
        namespace: str = DEFAULT_VECTOR_STORE,
        **kwargs: Any,
    ) -> ZeusDBVectorStore:
        """
        Load the index that `StorageContext.persist` saved in `persist_dir`.

        An error ZeusDB raises for a path it cannot load reaches the caller
        with its reason.
        """
        path = os.path.join(
            persist_dir, f"{namespace}{NAMESPACE_SEP}{DEFAULT_PERSIST_FNAME}"
        )
        return cls.load_index(path, **kwargs)

    def get_vector_count(self) -> int:
        """
        Return the number of vectors in the index.

        An error ZeusDB raises reaches the caller with its reason.
        """
        return int(self._index.get_vector_count())

    def get_zeusdb_stats(self) -> dict[str, Any]:
        """
        Return ZeusDB's statistics of the index.

        An error ZeusDB raises reaches the caller with its reason.
        """
        return dict(self._index.get_stats())

    def save_index(self, path: str) -> bool:
        """
        Save the index to disk.

        A save into a path that holds a file, or a folder of other files,
        raises and leaves the path as it was.

        Returns:
            True once the index is saved.

        An error ZeusDB raises reaches the caller with its reason.
        """
        with operation_context("save_index", path=path):
            self._index.save(path)
        return True

    def info(self) -> str:
        """
        Get a human-readable info string about the index.

        Example:
        >>> print(vector_store.info())
        HNSWIndex(dim=1536, space=cosine, vectors=1200, quantized=True, ...)

        An error ZeusDB raises reaches the caller with its reason.
        """
        return str(self._index.info())

    # -------------------------------------------------------------------------
    # Quantization Methods
    # -------------------------------------------------------------------------

    def get_training_progress(self) -> float:
        """
        Get quantization training progress percentage.

        Returns:
            float: Training progress as percentage (0.0 to 100.0).
                Returns 0.0 if quantization is not configured.

        An error ZeusDB raises reaches the caller with its reason.

        Example:
            >>> progress = vector_store.get_training_progress()
            >>> print(f"Training: {progress:.1f}% complete")
        """
        return float(self._index.get_training_progress())

    def is_quantized(self) -> bool:
        """
        Check whether quantized search is currently active.

        Returns:
            bool: True if index is using quantized vectors for search,
            False otherwise.

        An error ZeusDB raises reaches the caller with its reason.

        Example:
            >>> if vector_store.is_quantized():
            ...     print("Using quantized search")
        """
        return bool(self._index.is_quantized())

    def can_use_quantization(self) -> bool:
        """
        Check whether quantization is available (e.g., PQ training completed).

        Returns:
            bool: True if quantization is trained and ready to use,
            False otherwise.

        An error ZeusDB raises reaches the caller with its reason.

        Example:
            >>> if vector_store.can_use_quantization():
            ...     print("Quantization ready")
        """
        return bool(self._index.can_use_quantization())

    def get_storage_mode(self) -> str:
        """
        Get current storage mode.

        Returns:
            str: Storage mode string. Possible values:
                - 'raw_only': Only raw vectors stored, with no quantization
                - 'raw_collecting_for_training': Raw vectors, collecting
                  training vectors
                - 'raw_ready_for_training': Raw vectors, with enough training
                  vectors collected
                - 'raw_trained_not_rebuilt': Trained, with the index not yet
                  rebuilt over its codes
                - 'quantized_active': Quantization is active

        An error ZeusDB raises reaches the caller with its reason.

        Example:
            >>> mode = vector_store.get_storage_mode()
            >>> print(f"Storage mode: {mode}")
        """
        return str(self._index.get_storage_mode())

    def get_quantization_info(self) -> dict[str, Any] | None:
        """
        Get detailed quantization information.

        Returns:
            Optional[Dict]: Dictionary containing quantization details:
                - compression_ratio: Memory compression factor
                - memory_mb: Estimated memory usage in megabytes
                - subvectors: Number of subvectors used
                - bits: Bits per quantized code
                - trained: Whether training is complete
                - training_size: Number of vectors used for training
                Returns None if quantization is not configured.

        An error ZeusDB raises reaches the caller with its reason.

        Example:
            >>> info = vector_store.get_quantization_info()
            >>> if info:
            ...     print(f"Compression: {info['compression_ratio']:.1f}x")
            ...     print(f"Memory: {info['memory_mb']:.2f} MB")
        """
        info = self._index.get_quantization_info()
        return None if info is None else dict(info)
