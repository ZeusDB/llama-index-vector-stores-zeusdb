# tests/test_vector_stores_zeusdb.py
"""Unit tests of ZeusDBVectorStore over a stand-in for the ZeusDB index."""

from __future__ import annotations

import builtins
from collections.abc import Iterator
import datetime
import decimal
import importlib.metadata
import logging
import math
import os
import sys
from typing import Any
import uuid

import numpy as np
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
import pytest

from llama_index.core.schema import (
    IndexNode,
    NodeRelationship,
    RelatedNodeInfo,
    TextNode,
)
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
)
from llama_index.vector_stores.zeusdb import ZeusDBVectorStore, base


class StandInAddResult:
    def __init__(self, inserted: int, errors: list[str]) -> None:
        self.total_inserted = inserted
        self.total_errors = len(errors)
        self.errors = errors


class StandInIndex:
    """Answers the calls the store makes of a ZeusDB index, and records them."""

    def __init__(self, space: str = "cosine", dim: int = 3) -> None:
        self.space = space
        self.dim = dim
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.hits: list[dict[str, Any]] = []
        self.records: dict[str, dict[str, Any]] = {}
        self.refuse: set[str] = set()
        self.fail: Exception | None = None

    def _call(self, name: str, **kwargs: Any) -> None:
        self.calls.append((name, kwargs))
        if self.fail is not None:
            raise self.fail

    def calls_to(self, name: str) -> list[dict[str, Any]]:
        return [kwargs for called, kwargs in self.calls if called == name]

    def add(self, data: dict[str, Any], overwrite: bool = True) -> StandInAddResult:
        self._call("add", data=data, overwrite=overwrite)
        errors = []
        for record_id, metadata in zip(data["ids"], data["metadatas"]):
            if record_id in self.refuse:
                errors.append(f"Vector {record_id}: refused by the stand-in")
            else:
                self.records[record_id] = metadata
        return StandInAddResult(len(data["ids"]) - len(errors), errors)

    def search(self, **kwargs: Any) -> list[dict[str, Any]]:
        self._call("search", **kwargs)
        return self.hits[: kwargs["top_k"]]

    def get_records(
        self, ids: list[str], return_vector: bool = True
    ) -> list[dict[str, Any]]:
        self._call("get_records", ids=ids, return_vector=return_vector)
        return [
            {"id": i, "metadata": self.records[i]} for i in ids if i in self.records
        ]

    def count(self, filter: dict[str, Any] | None = None) -> int:
        self._call("count", filter=filter)
        return len(self.hits)

    def remove_where(self, filter: dict[str, Any]) -> int:
        self._call("remove_where", filter=filter)
        return 0

    def remove_points(self, ids: list[str]) -> list[str]:
        self._call("remove_points", ids=ids)
        return []

    def clear(self) -> int:
        self._call("clear")
        return 0

    def save(self, path: str) -> None:
        self._call("save", path=path)

    def get_vector_count(self) -> int:
        self._call("get_vector_count")
        return len(self.records)

    def get_stats(self) -> dict[str, str]:
        self._call("get_stats")
        return {"space": self.space}

    def info(self) -> str:
        self._call("info")
        return "StandInIndex"

    def get_training_progress(self) -> float:
        self._call("get_training_progress")
        return 0.0

    def is_quantized(self) -> bool:
        self._call("is_quantized")
        return False

    def can_use_quantization(self) -> bool:
        self._call("can_use_quantization")
        return False

    def get_storage_mode(self) -> str:
        self._call("get_storage_mode")
        return "raw_only"

    def get_quantization_info(self) -> dict[str, Any] | None:
        self._call("get_quantization_info")
        return None

    def list(
        self, number: int = 10, offset: int = 0, after: str | None = None
    ) -> builtins.list[tuple[str, dict[str, Any]]]:
        self._call("list", number=number, after=after)
        items = list(self.records.items())
        start = 0 if after is None else [k for k, _ in items].index(after) + 1
        return items[start : start + number]


def text_record(text: str, node_id: str) -> dict[str, Any]:
    node = TextNode(text=text, id_=node_id)
    return {
        "_node_content": node.model_dump_json(),
        "_node_type": "TextNode",
        "node_id": node_id,
    }


def hit(
    node_id: str, score: float, vector: list[float] | None = None
) -> dict[str, Any]:
    found: dict[str, Any] = {
        "id": node_id,
        "score": score,
        "metadata": text_record(f"text {node_id}", node_id),
    }
    if vector is not None:
        found["vector"] = vector
    return found


def node(
    node_id: str, metadata: dict[str, Any] | None = None, embedding: Any = "default"
) -> TextNode:
    return TextNode(
        text=f"text {node_id}",
        id_=node_id,
        metadata=metadata or {},
        embedding=[1.0, 0.0, 0.0] if embedding == "default" else embedding,
    )


def query(**kwargs: Any) -> VectorStoreQuery:
    kwargs.setdefault("query_embedding", [1.0, 0.0, 0.0])
    kwargs.setdefault("similarity_top_k", 3)
    return VectorStoreQuery(**kwargs)


@pytest.fixture
def index() -> StandInIndex:
    return StandInIndex()


@pytest.fixture
def store(index: StandInIndex) -> ZeusDBVectorStore:
    return ZeusDBVectorStore(zeusdb_index=index)


@pytest.fixture
def zeusdb_log(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    zeusdb_logger = logging.getLogger("zeusdb.vector")
    level, propagate = zeusdb_logger.level, zeusdb_logger.propagate
    zeusdb_logger.addHandler(caplog.handler)
    zeusdb_logger.setLevel(logging.DEBUG)
    zeusdb_logger.propagate = False
    try:
        yield caplog
    finally:
        zeusdb_logger.removeHandler(caplog.handler)
        zeusdb_logger.setLevel(level)
        zeusdb_logger.propagate = propagate


# ---------------------------------------------------------------- scores


@pytest.mark.parametrize(
    ("space", "expected"),
    [
        ("cosine", [1.0, 0.5, -1.0]),
        ("dot", [1.0, 0.5, -1.0]),
        ("l2", [1.0, 1.0 / 1.5, 1.0 / 3.0]),
        ("l1", [1.0, 1.0 / 1.5, 1.0 / 3.0]),
    ],
)
def test_scores_are_higher_for_closer_matches_in_each_space(
    space: str, expected: list[float]
) -> None:
    index = StandInIndex(space=space)
    index.hits = [hit("a", 0.0), hit("b", 0.5), hit("c", 2.0)]
    result = ZeusDBVectorStore(zeusdb_index=index).query(query())
    assert result.ids == ["a", "b", "c"]
    assert result.similarities == pytest.approx(expected)


@pytest.mark.parametrize(
    ("space", "lowest"),
    [
        ("cosine", -sys.float_info.max),
        ("dot", -sys.float_info.max),
        ("l2", 0.0),
        ("l1", 0.0),
    ],
)
@pytest.mark.parametrize("distance", [math.inf, -math.inf, math.nan])
def test_a_distance_that_is_not_finite_scores_lowest_and_stays_last(
    space: str, lowest: float, distance: float
) -> None:
    index = StandInIndex(space=space)
    index.hits = [hit("a", 0.1), hit("b", 1.5), hit("c", distance)]
    result = ZeusDBVectorStore(zeusdb_index=index).query(query())
    assert result.ids == ["a", "b", "c"]
    assert result.similarities is not None
    assert result.similarities[2] == lowest
    assert all(math.isfinite(s) for s in result.similarities)
    assert min(result.similarities) == lowest


# ---------------------------------------------------------------- metrics


class StandInDatabase:
    created: list[dict[str, Any]] = []
    loaded: list[str] = []

    def create(self, **kwargs: Any) -> StandInIndex:
        StandInDatabase.created.append(kwargs)
        return StandInIndex(space=kwargs["space"], dim=kwargs["dim"])

    def load(self, path: str) -> StandInIndex:
        StandInDatabase.loaded.append(path)
        return StandInIndex(space="l1")


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch) -> type[StandInDatabase]:
    StandInDatabase.created = []
    StandInDatabase.loaded = []
    monkeypatch.setattr(base, "VectorDatabase", StandInDatabase)
    return StandInDatabase


@pytest.mark.parametrize(
    ("distance", "space"),
    [
        (None, "cosine"),
        ("cosine", "cosine"),
        ("COSINE", "cosine"),
        ("dot", "dot"),
        ("l2", "l2"),
        ("euclidean", "l2"),
        ("l1", "l1"),
        ("Manhattan", "l1"),
    ],
)
def test_distance_names_the_metric_of_a_new_index(
    database: type[StandInDatabase], distance: str | None, space: str
) -> None:
    ZeusDBVectorStore(dim=3, distance=distance)
    assert database.created[-1]["space"] == space


def test_a_space_keyword_names_the_metric_and_must_agree_with_distance(
    database: type[StandInDatabase],
) -> None:
    ZeusDBVectorStore(dim=3, space="dot")
    assert database.created[-1]["space"] == "dot"
    ZeusDBVectorStore(dim=3, distance="euclidean", space="L2")
    assert database.created[-1]["space"] == "l2"
    with pytest.raises(ValueError, match="name different metrics"):
        ZeusDBVectorStore(dim=3, distance="cosine", space="dot")


@pytest.mark.parametrize("distance", ["bogus", "ip", "inner_product", ""])
def test_an_unknown_distance_raises(
    database: type[StandInDatabase], distance: str
) -> None:
    with pytest.raises(ValueError, match="Unknown distance"):
        ZeusDBVectorStore(dim=3, distance=distance)
    assert database.created == []


def test_the_store_reads_the_metric_of_the_index_it_holds() -> None:
    index = StandInIndex(space="l2")
    index.hits = [hit("a", 1.0)]
    assert ZeusDBVectorStore(zeusdb_index=index).query(query()).similarities == [0.5]
    assert ZeusDBVectorStore(zeusdb_index=index, distance="euclidean")
    with pytest.raises(ValueError, match="disagrees with the index's metric 'l2'"):
        ZeusDBVectorStore(zeusdb_index=index, distance="cosine")


def test_an_index_that_reports_another_metric_raises() -> None:
    with pytest.raises(ValueError, match="reports the distance metric 'hamming'"):
        ZeusDBVectorStore(zeusdb_index=StandInIndex(space="hamming"))


def test_load_index_and_from_persist_dir_read_the_index_metric(
    database: type[StandInDatabase],
) -> None:
    assert ZeusDBVectorStore.load_index("saved.zdb")._space == "l1"
    store = ZeusDBVectorStore.from_persist_dir("storage")
    assert store._space == "l1"
    assert database.loaded[-1] == os.path.join("storage", "default__vector_store.json")
    ZeusDBVectorStore.from_persist_dir("storage", namespace="other")
    assert database.loaded[-1] == os.path.join("storage", "other__vector_store.json")
    with pytest.raises(ValueError, match="disagrees"):
        ZeusDBVectorStore.load_index("saved.zdb", distance="cosine")


# ---------------------------------------------------------------- filters

F = MetadataFilter
OP = FilterOperator


def translated(store: ZeusDBVectorStore, index: StandInIndex, **kwargs: Any) -> Any:
    store.query(query(**kwargs))
    return index.calls_to("search")[-1].get("filter")


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ([F(key="k", value="a")], {"k": {"eq": "a"}}),
        (
            [F(key="k", value=1, operator=OP.NE)],
            {
                "$or": [
                    {"k": {"ne": 1}},
                    {"k": {"is_missing": True}},
                    {"k": {"is_null": True}},
                ]
            },
        ),
        ([F(key="k", value=2.5, operator=OP.GT)], {"k": {"gt": 2.5}}),
        ([F(key="k", value=2, operator=OP.LTE)], {"k": {"lte": 2}}),
        ([F(key="k", value=["a", "b"], operator=OP.IN)], {"k": {"in": ["a", "b"]}}),
        (
            [F(key="k", value=["a"], operator=OP.NIN)],
            {
                "$or": [
                    {"k": {"nin": ["a"]}},
                    {"k": {"is_missing": True}},
                    {"k": {"is_null": True}},
                ]
            },
        ),
        (
            [F(key="k", value=["a", "b"], operator=OP.ANY)],
            {"$or": [{"k": {"contains": "a"}}, {"k": {"contains": "b"}}]},
        ),
        (
            [F(key="k", value=["a", "b"], operator=OP.ALL)],
            {"$and": [{"k": {"contains": "a"}}, {"k": {"contains": "b"}}]},
        ),
        (
            [F(key="k", value=[], operator=OP.ALL)],
            {"k": {"exists": True, "is_null": False}},
        ),
        ([F(key="k", value=[], operator=OP.ANY)], {"$or": []}),
        ([F(key="k", value="a", operator=OP.CONTAINS)], {"k": {"contains": "a"}}),
        (
            [F(key="k", value="al", operator=OP.TEXT_MATCH)],
            {"k": {"contains": "al", "startswith": ""}},
        ),
        (
            [F(key="k", value=None, operator=OP.IS_EMPTY)],
            {
                "$or": [
                    {"k": {"is_missing": True}},
                    {"k": {"is_null": True}},
                    {"k": {"eq": ""}},
                    {"k": {"eq": []}},
                ]
            },
        ),
        (
            [
                F(key="y", value=2021, operator=OP.GTE),
                F(key="y", value=2024, operator=OP.LTE),
            ],
            {"$and": [{"y": {"gte": 2021}}, {"y": {"lte": 2024}}]},
        ),
    ],
)
def test_each_operator_translates_to_zeusdb(
    store: ZeusDBVectorStore,
    index: StandInIndex,
    filters: list[MetadataFilter | MetadataFilters],
    expected: dict[str, Any],
) -> None:
    assert (
        translated(store, index, filters=MetadataFilters(filters=filters)) == expected
    )


def test_and_or_not_and_nesting_translate_to_zeusdb(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    a, c = F(key="cat", value="a"), F(key="cat", value="c")
    year = F(key="year", value=2022, operator=OP.GTE)
    cases = [
        (
            MetadataFilters(filters=[a, c], condition=FilterCondition.OR),
            {"$or": [{"cat": {"eq": "a"}}, {"cat": {"eq": "c"}}]},
        ),
        (
            MetadataFilters(filters=[a, c], condition=FilterCondition.NOT),
            {"$not": {"$or": [{"cat": {"eq": "a"}}, {"cat": {"eq": "c"}}]}},
        ),
        (
            MetadataFilters(filters=[a], condition=FilterCondition.NOT),
            {"$not": {"$or": [{"cat": {"eq": "a"}}]}},
        ),
        (
            MetadataFilters(
                filters=[
                    MetadataFilters(filters=[a, c], condition=FilterCondition.OR),
                    year,
                ]
            ),
            {
                "$and": [
                    {"$or": [{"cat": {"eq": "a"}}, {"cat": {"eq": "c"}}]},
                    {"year": {"gte": 2022}},
                ]
            },
        ),
        (
            MetadataFilters(
                filters=[MetadataFilters(filters=[], condition=FilterCondition.OR), a]
            ),
            {"$and": [{"$and": []}, {"cat": {"eq": "a"}}]},
        ),
    ]
    for filters, expected in cases:
        assert translated(store, index, filters=filters) == expected


@pytest.mark.parametrize(
    "condition", [FilterCondition.AND, FilterCondition.OR, FilterCondition.NOT, None]
)
def test_an_empty_list_of_filters_does_not_filter(
    store: ZeusDBVectorStore, index: StandInIndex, condition: FilterCondition | None
) -> None:
    filters = MetadataFilters(filters=[], condition=condition)
    assert translated(store, index, filters=filters) is None


@pytest.mark.parametrize(
    ("operator", "value", "words"),
    [
        (OP.TEXT_MATCH_INSENSITIVE, "a", "no case-insensitive text match"),
        (OP.GT, "2024-01-01", "compares numbers, with a value of type str"),
        (OP.LTE, [1, 2], "compares numbers, with a value of type list"),
        (OP.IN, "abc", "takes a list of values, with a value of type str"),
        (OP.NIN, 5, "takes a list of values, with a value of type int"),
        (OP.ANY, "x", "takes a list of values"),
        (OP.ALL, 2.5, "takes a list of values"),
        (OP.TEXT_MATCH, 5, "matches text, with a value of type int"),
        (OP.TEXT_MATCH, ["a"], "matches text, with a value of type list"),
        (OP.EQ, None, "uses EQ with the value None"),
        (OP.NE, None, "uses NE with the value None"),
        (OP.CONTAINS, None, "Use IS_EMPTY"),
    ],
)
def test_a_filter_zeusdb_cannot_evaluate_raises_before_the_search(
    store: ZeusDBVectorStore,
    index: StandInIndex,
    operator: FilterOperator,
    value: Any,
    words: str,
) -> None:
    filters = MetadataFilters(filters=[F(key="k", value=value, operator=operator)])
    with pytest.raises(ValueError, match=words):
        store.query(query(filters=filters))
    assert index.calls_to("search") == []


def test_doc_ids_and_node_ids_restrict_the_search(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    index.records = {"t1": text_record("one", "t1"), "t2": text_record("two", "t2")}
    flt = translated(
        store,
        index,
        filters=MetadataFilters(filters=[F(key="k", value="a")]),
        doc_ids=["d1"],
        node_ids=["t1", 3],
    )
    assert flt == {
        "$and": [
            {"k": {"eq": "a"}},
            {"ref_doc_id": {"in": ["d1"]}},
            {"node_id": {"in": ["t1", "3"]}},
        ]
    }


def test_a_list_of_index_nodes_alone_keeps_the_text_nodes_in_the_search(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    side = IndexNode(text="pointer", id_="i1", index_id="other")
    index.records = {
        "i1": {"_node_content": side.model_dump_json(), "_node_type": "IndexNode"},
        "t1": text_record("one", "t1"),
    }
    assert translated(store, index, node_ids=["i1", "missing"]) == {
        "$or": [
            {"node_id": {"in": ["i1", "missing"]}},
            {"$not": {"_node_type": {"in": ["IndexNode", "ImageNode"]}}},
        ]
    }
    assert translated(store, index, node_ids=["i1", "t1"]) == {
        "node_id": {"in": ["i1", "t1"]}
    }
    assert translated(store, index, node_ids=["missing"]) == {
        "node_id": {"in": ["missing"]}
    }


@pytest.mark.parametrize("empty", [None, []])
def test_empty_doc_ids_and_node_ids_do_not_restrict(
    store: ZeusDBVectorStore, index: StandInIndex, empty: list[str] | None
) -> None:
    assert translated(store, index, doc_ids=empty, node_ids=empty) is None


# ---------------------------------------------------------------- query


@pytest.mark.parametrize(
    "mode", [m for m in VectorStoreQueryMode if m.value not in ("default", "mmr")]
)
def test_query_modes_other_than_default_and_mmr_raise(
    store: ZeusDBVectorStore, index: StandInIndex, mode: VectorStoreQueryMode
) -> None:
    with pytest.raises(ValueError, match=f"not {mode.value}"):
        store.query(query(mode=mode))
    assert index.calls_to("search") == []


@pytest.mark.parametrize("embedding", [None, []])
def test_a_query_with_no_embedding_raises(
    store: ZeusDBVectorStore, embedding: list[float] | None
) -> None:
    with pytest.raises(ValueError, match="no query_embedding"):
        store.query(query(query_embedding=embedding))


def test_similarity_top_k_sizes_a_dense_search(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    index.hits = [hit(str(i), 0.1 * i) for i in range(6)]
    result = store.query(query(similarity_top_k=1, hybrid_top_k=5))
    assert result.ids == ["0"]
    assert index.calls_to("search")[-1]["top_k"] == 1


def test_a_query_returns_nodes_with_their_text(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    index.hits = [hit("a", 0.0), hit("b", 0.2)]
    result = store.query(query())
    assert result.nodes is not None
    assert [n.get_content() for n in result.nodes] == ["text a", "text b"]


def test_a_page_of_records_without_node_content_returns_ids_alone(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    index.hits = [{"id": "bare", "score": 0.0, "metadata": {"node_id": "bare"}}]
    result = store.query(query())
    assert result.nodes is None
    assert result.ids == ["bare"]
    assert result.similarities == [1.0]


def test_a_page_mixing_records_with_and_without_node_content_raises(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    index.hits = [hit("full", 0.0), {"id": "bare", "score": 0.1, "metadata": {}}]
    with pytest.raises(ValueError, match="The records 'bare' hold no node content"):
        store.query(query())


@pytest.mark.parametrize(
    "vector", [[1.0, 0.0, 0.0], (1.0, 0.0, 0.0), np.array([1.0, 0.0, 0.0])]
)
def test_mmr_returns_at_most_k_on_the_scale_of_a_plain_search(
    store: ZeusDBVectorStore, index: StandInIndex, vector: Any
) -> None:
    index.hits = [
        hit("a", 0.0, [1.0, 0.0, 0.0]),
        hit("b", 0.01, [0.99, 0.01, 0.0]),
        hit("c", 0.4, [0.6, 0.8, 0.0]),
        hit("d", 0.5, [0.5, 0.0, 0.866]),
    ]
    result = store.query(query(query_embedding=vector, similarity_top_k=2), mmr=True)
    assert result.ids is not None and len(result.ids) == 2
    plain = {h["id"]: 1.0 - h["score"] for h in index.hits}
    assert result.similarities == pytest.approx([plain[i] for i in result.ids])
    assert index.calls_to("search")[-1]["return_vector"] is True


def test_mmr_without_the_vectors_keeps_the_search_order_and_warns(
    store: ZeusDBVectorStore, index: StandInIndex, zeusdb_log: pytest.LogCaptureFixture
) -> None:
    index.hits = [hit("a", 0.0), hit("b", 0.1), hit("c", 0.2)]
    result = store.query(query(similarity_top_k=2, mode=VectorStoreQueryMode.MMR))
    assert result.ids == ["a", "b"]
    warnings = [r for r in zeusdb_log.records if r.levelno == logging.WARNING]
    assert ["MMR needs the vector" in r.getMessage() for r in warnings] == [True]


def test_the_broadened_search_stays_within_zeusdb_ceiling(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    index.records = {str(i): text_record("t", str(i)) for i in range(5)}
    index.hits = [hit("0", 0.0)]
    store.query(query(similarity_top_k=4), mmr=True, fetch_k=20_000)
    broader = index.calls_to("search")[-1]
    assert broader["ef_search"] == 131_072
    assert broader["top_k"] == 20_000


def test_an_error_in_the_broadened_search_reaches_the_caller(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    index.records = {str(i): text_record("t", str(i)) for i in range(5)}
    index.hits = [hit("0", 0.0)]

    def failing_search(**kwargs: Any) -> list[dict[str, Any]]:
        if "ef_search" in kwargs:
            raise RuntimeError("broadened search refused")
        return index.hits

    index.search = failing_search  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="broadened search refused"):
        store.query(query(similarity_top_k=3))


# ---------------------------------------------------------------- adding


def test_add_stores_each_node_with_its_content_and_returns_its_id(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    assert store.add([node("a", {"k": 1}), node("b")]) == ["a", "b"]
    data = index.calls_to("add")[0]["data"]
    assert data["ids"] == ["a", "b"]
    first = data["metadatas"][0]
    assert first["k"] == 1
    assert first["node_id"] == "a"
    assert first["_node_type"] == "TextNode"
    assert "text a" in first["_node_content"]
    assert store.add([]) == []


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (datetime.date(2026, 1, 2), "a value of type datetime.date at key 'k'"),
        (
            datetime.datetime(2026, 1, 2, 3, 4),
            "a value of type datetime.datetime at key 'k'",
        ),
        (uuid.UUID(int=1), "a value of type uuid.UUID at key 'k'"),
        (decimal.Decimal("1.5"), "a value of type decimal.Decimal at key 'k'"),
        ((1, 2), "a value of type tuple at key 'k'"),
        ({1, 2}, "a value of type set at key 'k'"),
        (np.float32(1.5), "a value of type numpy.float32 at key 'k'"),
        (np.int64(3), "a value of type numpy.int64 at key 'k'"),
        (np.bool_(True), "a value of type numpy.bool"),
        (2**63, "an int outside the range from -2\\*\\*63 to 2\\*\\*63 - 1 at key 'k'"),
        (math.inf, "a float that is not finite at key 'k'"),
        ("a\ud800", "a str with a lone surrogate at key 'k'"),
        (["ok", (1,)], "a value of type tuple at key 'k', item 1"),
        ({"inner": {1: "x"}}, "a key of type int at key 'k', key 'inner'"),
    ],
)
def test_add_refuses_metadata_zeusdb_does_not_store_before_anything_is_stored(
    store: ZeusDBVectorStore, index: StandInIndex, value: Any, words: str
) -> None:
    with pytest.raises(ValueError, match=words) as raised:
        store.add([node("good"), node("bad", {"k": value})])
    assert str(raised.value).startswith("The metadata of node 1, id 'bad', holds ")
    assert str(raised.value).endswith("This call stored no nodes.")
    assert index.calls_to("add") == []


def test_the_message_for_a_date_in_metadata_reads_in_full(
    store: ZeusDBVectorStore,
) -> None:
    with pytest.raises(ValueError) as raised:
        store.add([node("bad", {"k": datetime.date(2026, 1, 2)})])
    assert str(raised.value) == (
        "The metadata of node 0, id 'bad', holds a value of type datetime.date at "
        "key 'k'. A metadata value is None, a bool, an int, a float, a str, a list "
        "or a dict. This call stored no nodes."
    )


def nested(levels: int) -> Any:
    value: Any = "leaf"
    for _ in range(levels):
        value = [value]
    return value


def test_add_raises_where_llamaindex_cannot_write_a_node(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    bad = node("bad")
    bad.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
        node_id="doc", metadata={"k": np.float32(1.5)}
    )
    with pytest.raises(ValueError) as raised:
        store.add([node("good"), bad])
    assert str(raised.value).startswith(
        "LlamaIndex cannot write node 1, id 'bad', as JSON: "
    )
    assert "numpy.float32" in str(raised.value)
    assert str(raised.value).endswith("This call stored no nodes.")
    assert index.calls_to("add") == []
    assert store.add([node("shallow", {"k": nested(50)})]) == ["shallow"]


def test_add_refuses_metadata_nested_past_zeusdb_limit(
    store: ZeusDBVectorStore,
) -> None:
    with pytest.raises(
        ValueError, match="lists and dicts nested deeper than 128 levels"
    ):
        store.add([node("deep", {"k": nested(127)})])


def test_add_raises_for_a_node_with_no_embedding(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    with pytest.raises(ValueError, match="The embedding of node 1, id 'b', is missing"):
        store.add([node("a"), node("b", embedding=None)])
    assert index.calls_to("add") == []


def test_add_raises_for_two_nodes_that_share_an_id(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    with pytest.raises(ValueError, match="Nodes 0 and 2 share the id 'a'"):
        store.add([node("a"), node("b"), node("a")])
    assert index.calls_to("add") == []


def test_add_states_what_zeusdb_stored_and_quotes_its_reasons(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    index.refuse = {"b"}
    with pytest.raises(ValueError) as raised:
        store.add([node("a"), node("b")])
    assert str(raised.value) == (
        "ZeusDB stored 1 of 2 nodes and refused 1.\nVector b: refused by the stand-in"
    )


# ---------------------------------------------------------------- deletion


def test_delete_removes_the_nodes_of_a_document(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    store.delete("doc-1")
    assert index.calls_to("remove_where") == [{"filter": {"ref_doc_id": "doc-1"}}]


def test_delete_nodes_by_ids_by_filters_and_by_both(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    filters = MetadataFilters(filters=[F(key="g", value=1)])
    store.delete_nodes(node_ids=["a", 1])  # type: ignore[list-item]
    store.delete_nodes(filters=filters)
    store.delete_nodes(node_ids=["a"], filters=filters)
    store.delete_nodes(node_ids=[], filters=filters)
    assert index.calls_to("remove_points") == [{"ids": ["a", "1"]}]
    assert index.calls_to("remove_where") == [
        {"filter": {"g": {"eq": 1}}},
        {"filter": {"$and": [{"node_id": {"in": ["a"]}}, {"g": {"eq": 1}}]}},
    ]


@pytest.mark.parametrize("filters", [None, MetadataFilters(filters=[])])
def test_delete_nodes_needs_ids_or_filters(
    store: ZeusDBVectorStore, index: StandInIndex, filters: MetadataFilters | None
) -> None:
    with pytest.raises(ValueError, match="needs node_ids, filters or both"):
        store.delete_nodes(filters=filters)
    assert index.calls == []


def test_get_nodes_by_ids_and_all_of_them(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    index.records = {"a": text_record("one", "a"), "b": text_record("two", "b")}
    assert [n.get_content() for n in store.get_nodes(node_ids=["b", "x"])] == ["two"]
    assert [n.node_id for n in store.get_nodes()] == ["a", "b"]
    index.records["bare"] = {"node_id": "bare"}
    with pytest.raises(ValueError, match="The record 'bare' holds no node content"):
        store.get_nodes(node_ids=["bare"])


# ---------------------------------------------------------------- errors


@pytest.mark.parametrize(
    "method",
    [
        "get_vector_count",
        "get_zeusdb_stats",
        "info",
        "get_training_progress",
        "is_quantized",
        "can_use_quantization",
        "get_storage_mode",
        "get_quantization_info",
        "clear",
    ],
)
def test_each_getter_raises_the_index_error(
    store: ZeusDBVectorStore, index: StandInIndex, method: str
) -> None:
    index.fail = RuntimeError("index fault")
    with pytest.raises(RuntimeError, match="index fault"):
        getattr(store, method)()


def test_save_index_returns_true_and_raises_the_index_error(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    assert store.save_index("saved.zdb") is True
    assert index.calls_to("save") == [{"path": "saved.zdb"}]
    index.fail = RuntimeError("the folder holds other files")
    with pytest.raises(RuntimeError, match="the folder holds other files"):
        store.save_index("saved.zdb")
    with pytest.raises(RuntimeError, match="the folder holds other files"):
        store.persist("storage/default__vector_store.json")


def test_no_error_record_precedes_a_deliberate_raise(
    store: ZeusDBVectorStore, zeusdb_log: pytest.LogCaptureFixture
) -> None:
    bad = MetadataFilters(
        filters=[F(key="k", value="a", operator=OP.TEXT_MATCH_INSENSITIVE)]
    )
    for call in (
        lambda: store.add([node("bad", {"k": datetime.date(2026, 1, 2)})]),
        lambda: store.query(query(mode=VectorStoreQueryMode.SPARSE)),
        lambda: store.query(query(filters=bad)),
        lambda: store.delete_nodes(),
    ):
        with pytest.raises(ValueError):
            call()
    assert [r for r in zeusdb_log.records if r.levelno >= logging.ERROR] == []


def test_a_failed_search_logs_one_error_record_and_no_vector(
    store: ZeusDBVectorStore, index: StandInIndex, zeusdb_log: pytest.LogCaptureFixture
) -> None:
    index.fail = RuntimeError("search refused")
    with pytest.raises(RuntimeError, match="search refused"):
        store.query(query(query_embedding=[0.123456789, 0.987654321, 0.5]))
    errors = [r for r in zeusdb_log.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert zeusdb_log.records
    for record in zeusdb_log.records:
        assert "0.123456789" not in repr(vars(record))


# ---------------------------------------------------------------- interface


def test_the_store_keeps_text_and_names_its_class(store: ZeusDBVectorStore) -> None:
    assert store.stores_text is True
    assert ZeusDBVectorStore.class_name() == "ZeusDBVectorStore"
    assert store.to_dict()["class_name"] == "ZeusDBVectorStore"


async def test_the_async_methods_run_the_store_methods(
    store: ZeusDBVectorStore, index: StandInIndex
) -> None:
    assert await store.async_add([node("a")]) == ["a"]
    index.hits = [hit("a", 0.0)]
    assert (await store.aquery(query())).ids == ["a"]
    assert [n.node_id for n in await store.aget_nodes(node_ids=["a"])] == ["a"]
    await store.adelete("doc")
    await store.adelete_nodes(node_ids=["a"])
    await store.aclear()
    assert [name for name, _ in index.calls][-3:] == [
        "remove_where",
        "remove_points",
        "clear",
    ]


def test_the_installed_package_requires_the_supported_ranges() -> None:
    requires = {
        r.name: r.specifier
        for r in map(
            Requirement,
            importlib.metadata.requires("llama-index-vector-stores-zeusdb") or [],
        )
    }
    assert requires["zeusdb"] == SpecifierSet(">=0.3.0,<0.4.0")
    assert requires["llama-index-core"] == SpecifierSet(">=0.14.6,<0.15")
    assert (
        importlib.metadata.metadata("llama-index-vector-stores-zeusdb")[
            "Requires-Python"
        ]
        == ">=3.10"
    )
