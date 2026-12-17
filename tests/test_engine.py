# tests/test_engine.py
"""Tests of ZeusDBVectorStore on the real ZeusDB engine, held to LlamaIndex's
SimpleVectorStore where LlamaIndex gives a reference."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
import datetime
import decimal
import hashlib
import logging
import math
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pytest
from zeusdb import VectorDatabase

from llama_index.core import (
    Document,
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.indices.base import BaseIndex
from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.llms import MockLLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import (
    BaseNode,
    IndexNode,
    NodeRelationship,
    QueryBundle,
    RelatedNodeInfo,
    TextNode,
)
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
)
from llama_index.core.vector_stores.utils import (
    build_metadata_filter_fn,
    node_to_metadata_dict,
)
from llama_index.vector_stores.zeusdb import ZeusDBVectorStore

F = MetadataFilter
OP = FilterOperator


class WordEmbedding(BaseEmbedding):
    """A stand-in embedding of 8 dimensions: hashed words at unit length."""

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * 8
        for word in text.lower().split():
            v[hashlib.sha256(word.encode("utf-8")).digest()[0] % 8] += 1.0
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v] if n else [1.0] + [0.0] * 7

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)


EMBED = WordEmbedding()


@pytest.fixture(autouse=True)
def stand_in_models() -> Iterator[None]:
    embed_model, llm = Settings._embed_model, Settings._llm
    Settings.embed_model = EMBED
    Settings.llm = MockLLM()
    try:
        yield
    finally:
        Settings._embed_model, Settings._llm = embed_model, llm


def unit(i: int, dim: int = 4) -> list[float]:
    v = [0.0] * dim
    v[i] = 1.0
    return v


def node(
    text: str,
    vector: list[float],
    metadata: dict[str, Any] | None = None,
    id_: str | None = None,
    ref: str | None = None,
) -> TextNode:
    kwargs: dict[str, Any] = {
        "text": text,
        "embedding": vector,
        "metadata": metadata or {},
    }
    if id_ is not None:
        kwargs["id_"] = id_
    made = TextNode(**kwargs)
    if ref is not None:
        made.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=ref)
    return made


def count(store: ZeusDBVectorStore) -> int:
    return int(store.client.get_vector_count())


def retrieved(index: BaseIndex[Any], text: str, k: int = 3) -> list[str]:
    return [
        n.node.get_content()
        for n in index.as_retriever(similarity_top_k=k).retrieve(text)
    ]


# ---------------------------------------------------------------- 3.1 metadata

REFUSED = {
    "datetime": datetime.datetime(2026, 1, 2, 3, 4, 5),
    "date": datetime.date(2026, 1, 2),
    "uuid": uuid.UUID(int=1),
    "decimal": decimal.Decimal("1.5"),
    "tuple": (1, 2),
    "set": {1, 2},
}


def add_through(path: str, store: ZeusDBVectorStore, value: Any) -> None:
    nodes: list[BaseNode] = [
        node("BAD text", unit(1), {"k": value}, id_="bad"),
        node("OK text", unit(0), {"k": "fine"}, id_="ok"),
    ]
    documents = [
        Document(text="BAD text", metadata={"k": value}),
        Document(text="OK text", metadata={"k": "fine"}),
    ]
    context = StorageContext.from_defaults(vector_store=store)
    if path == "add":
        store.add(nodes)
    elif path == "async_add":
        asyncio.run(store.async_add(nodes))
    elif path == "from_nodes":
        ZeusDBVectorStore.from_nodes(nodes)
    elif path == "VectorStoreIndex(nodes)":
        VectorStoreIndex(nodes, storage_context=context)
    elif path == "insert_nodes":
        VectorStoreIndex([], storage_context=context).insert_nodes(nodes)
    elif path == "VectorStoreIndex(use_async=True)":
        VectorStoreIndex(nodes, storage_context=context, use_async=True)
    elif path == "from_documents":
        VectorStoreIndex.from_documents(documents, storage_context=context)
    else:
        IngestionPipeline(
            transformations=[SentenceSplitter(), EMBED], vector_store=store
        ).run(documents=documents)


@pytest.mark.parametrize("value", REFUSED)
@pytest.mark.parametrize(
    "path",
    [
        "add",
        "async_add",
        "from_nodes",
        "VectorStoreIndex(nodes)",
        "insert_nodes",
        "VectorStoreIndex(use_async=True)",
        "from_documents",
        "IngestionPipeline",
    ],
)
def test_each_way_of_adding_refuses_metadata_zeusdb_does_not_store(
    path: str, value: str
) -> None:
    store = ZeusDBVectorStore(dim=4)
    with pytest.raises(ValueError, match="This call stored no nodes"):
        add_through(path, store, REFUSED[value])
    assert count(store) == 0


def nested(levels: int) -> Any:
    value: Any = "leaf"
    for _ in range(levels):
        value = [value]
    return value


class Color:
    pass


VALUES: dict[str, Any] = {
    "None": None,
    "bool": True,
    "int 0": 0,
    "int max": 2**63 - 1,
    "int min": -(2**63),
    "int past max": 2**63,
    "int past min": -(2**63) - 1,
    "float": 1.5,
    "float -0.0": -0.0,
    "float tiny": 5e-324,
    "float inf": math.inf,
    "float nan": math.nan,
    "numpy float64": np.float64(0.1),
    "numpy float32": np.float32(1.5),
    "numpy float16": np.float16(0.5),
    "numpy int64": np.int64(7),
    "numpy uint64 max": np.uint64(2**64 - 1),
    "numpy bool": np.bool_(True),
    "numpy longdouble": np.longdouble(0.5),
    "str": "plain",
    "str empty": "",
    "str unicode": "Zürich",
    "str emoji": "x\U0001f600y",
    "str nul": "a\x00b",
    "str lone surrogate": "a\ud800b",
    "bytes": b"ab",
    "datetime": datetime.datetime(2026, 1, 2),
    "date": datetime.date(2026, 1, 2),
    "time": datetime.time(3, 4),
    "uuid": uuid.UUID(int=1),
    "decimal": decimal.Decimal("1.5"),
    "complex": 1 + 2j,
    "tuple": (1, 2),
    "set": {1, 2},
    "frozenset": frozenset({1}),
    "list": [1, "a", None, [2.5]],
    "list empty": [],
    "dict": {"a": {"b": [1, 2]}},
    "dict empty": {},
    "dict int key": {1: "x"},
    "dict surrogate key": {"a\ud800": 1},
    "object": Color(),
    "ndarray": np.array([1.0, 2.0]),
    "nested 90": nested(90),
    "nested 100": nested(100),
    "nested 126": nested(126),
    "nested 127": nested(127),
}
PLACES: dict[str, Callable[[Any], dict[str, Any]]] = {
    "key": lambda v: {"k": v},
    "list item": lambda v: {"k": ["ok", v]},
    "dict key": lambda v: {"k": {"inner": v}},
}


def zeusdb_refuses(metadata: dict[str, Any]) -> bool:
    raw = VectorDatabase().create("hnsw", dim=2, space="cosine")
    result = raw.add({"ids": ["x"], "vectors": [[1.0, 0.0]], "metadatas": [metadata]})
    return bool(list(result.errors))


def llamaindex_cannot_write(metadata: dict[str, Any]) -> bool:
    try:
        node_to_metadata_dict(TextNode(text="t", metadata=metadata))
    except ValueError:
        return True
    return False


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("value", VALUES)
def test_adding_refuses_exactly_what_zeusdb_or_llamaindex_cannot_hold(
    value: str, place: str
) -> None:
    metadata = PLACES[place](VALUES[value])
    expected = zeusdb_refuses(metadata) or llamaindex_cannot_write(metadata)
    store = ZeusDBVectorStore(dim=2)
    try:
        store.add([node("t", [1.0, 0.0], metadata, id_="x")])
        refused = False
    except ValueError as raised:
        assert str(raised).endswith("This call stored no nodes.")
        refused = True
    assert refused == expected
    assert count(store) == (0 if refused else 1)


def test_metadata_comes_back_as_it_was_added() -> None:
    metadata = {
        "str": "plain",
        "int": 2**63 - 1,
        "float": 1.5,
        "bool": True,
        "none": None,
        "list": [1, "a", None, [2.5]],
        "dict": {"a": {"b": [1.0]}},
    }
    store = ZeusDBVectorStore(dim=4)
    store.add([node("t", unit(0), metadata, id_="x")])
    assert store.get_nodes(node_ids=["x"])[0].metadata == metadata
    result = store.query(VectorStoreQuery(query_embedding=unit(0), similarity_top_k=1))
    assert result.nodes is not None
    assert result.nodes[0].metadata == metadata


@pytest.mark.parametrize("levels", [90, 100, 126])
def test_nested_metadata_follows_llamaindex_and_comes_back_whole(levels: int) -> None:
    metadata = {"k": nested(levels)}
    store = ZeusDBVectorStore(dim=4)
    if llamaindex_cannot_write(metadata):
        with pytest.raises(ValueError, match="^LlamaIndex cannot write node 0"):
            store.add([node("t", unit(0), metadata, id_="x")])
        assert count(store) == 0
        return
    store.add([node("t", unit(0), metadata, id_="x")])
    assert store.get_nodes(node_ids=["x"])[0].metadata == metadata
    result = store.query(VectorStoreQuery(query_embedding=unit(0), similarity_top_k=1))
    assert result.nodes is not None
    assert result.nodes[0].metadata == metadata


def test_the_message_for_a_date_in_metadata_reads_in_full() -> None:
    store = ZeusDBVectorStore(dim=4)
    with pytest.raises(ValueError) as raised:
        store.add(
            [node("BAD", unit(1), {"released": datetime.date(2026, 1, 2)}, id_="notes")]
        )
    assert str(raised.value) == (
        "The metadata of node 0, id 'notes', holds a value of type datetime.date at "
        "key 'released'. A metadata value is None, a bool, an int, a float, a str, a "
        "list or a dict. This call stored no nodes."
    )


def test_a_vector_store_index_of_one_refused_node_raises_and_stores_nothing() -> None:
    store = ZeusDBVectorStore(dim=4)
    with pytest.raises(ValueError, match="datetime.date"):
        VectorStoreIndex(
            [node("ONLY BAD", unit(1), {"when": datetime.date(2026, 1, 2)}, id_="r1")],
            storage_context=StorageContext.from_defaults(vector_store=store),
        )
    assert count(store) == 0


# ---------------------------------------------------------------- 3.2 ids


def test_every_path_that_takes_an_id_passes_it_through_str() -> None:
    store = ZeusDBVectorStore(dim=4)
    store.add([node("one", unit(0), id_="1"), node("two", unit(1), id_="2")])
    assert [n.node_id for n in store.get_nodes(node_ids=[1])] == ["1"]  # type: ignore[list-item]
    store.delete_nodes(node_ids=[1])  # type: ignore[list-item]
    assert store.client.get_records(["1", "2"], return_vector=False)[0]["id"] == "2"
    assert count(store) == 1


def test_two_nodes_that_share_an_id_raise_before_anything_is_stored() -> None:
    store = ZeusDBVectorStore(dim=4)
    with pytest.raises(ValueError, match="Nodes 0 and 1 share the id 'same'"):
        store.add(
            [node("first", unit(0), id_="same"), node("second", unit(1), id_="same")]
        )
    assert count(store) == 0


def test_an_empty_string_id_is_stored() -> None:
    store = ZeusDBVectorStore(dim=4)
    assert store.add([node("blank", unit(0), id_="")]) == [""]
    assert count(store) == 1


# ---------------------------------------------------------------- 3.3 MMR


@pytest.fixture(scope="module")
def clusters() -> tuple[ZeusDBVectorStore, list[float]]:
    rng = np.random.default_rng(259)
    nodes = []
    for c in range(3):
        for j in range(8):
            v = np.array(unit(c, 8)) + rng.normal(0, 0.05, 8)
            nodes.append(
                node(
                    f"c{c}-{j}",
                    (v / np.linalg.norm(v)).tolist(),
                    {"c": c},
                    id_=f"c{c}-{j}",
                )
            )
    store = ZeusDBVectorStore(dim=8)
    store.add(nodes)
    q = np.array(unit(0, 8))
    q[1] = 0.3
    return store, (q / np.linalg.norm(q)).tolist()


@pytest.mark.parametrize("shape", ["list", "tuple", "ndarray"])
@pytest.mark.parametrize("trigger", ["mmr=True", "mode", "mmr_threshold"])
def test_mmr_returns_the_number_asked_for_on_the_scale_of_a_plain_search(
    clusters: tuple[ZeusDBVectorStore, list[float]], shape: str, trigger: str
) -> None:
    store, q = clusters
    embedding: Any = {"list": q, "tuple": tuple(q), "ndarray": np.array(q)}[shape]
    kwargs: dict[str, Any] = {"query_embedding": embedding, "similarity_top_k": 3}
    extra: dict[str, Any] = {}
    if trigger == "mode":
        kwargs["mode"] = VectorStoreQueryMode.MMR
    elif trigger == "mmr_threshold":
        kwargs["mmr_threshold"] = 0.5
    else:
        extra["mmr"] = True
    result = store.query(VectorStoreQuery(**kwargs), **extra)
    assert result.ids is not None and len(result.ids) == 3
    plain = store.query(VectorStoreQuery(query_embedding=q, similarity_top_k=24))
    assert plain.ids is not None and plain.similarities is not None
    scale = dict(zip(plain.ids, plain.similarities))
    assert result.similarities == pytest.approx([scale[i] for i in result.ids])


def test_mmr_picks_from_each_cluster_where_lambda_favors_diversity(
    clusters: tuple[ZeusDBVectorStore, list[float]],
) -> None:
    store, q = clusters
    result = store.query(
        VectorStoreQuery(query_embedding=q, similarity_top_k=3),
        mmr=True,
        mmr_lambda=0.5,
    )
    assert result.ids is not None
    assert sorted(i.split("-")[0] for i in result.ids) == ["c0", "c1", "c2"]


def test_a_retriever_in_mmr_mode_returns_k_nodes(
    clusters: tuple[ZeusDBVectorStore, list[float]],
) -> None:
    store, q = clusters
    index = VectorStoreIndex.from_vector_store(store)
    got = index.as_retriever(
        similarity_top_k=3, vector_store_query_mode="mmr"
    )._retrieve(QueryBundle(query_str="q", embedding=q))
    assert len(got) == 3


# ---------------------------------------------------------------- 3.4 refused searches


def test_searches_pass_on_the_error_zeusdb_raises() -> None:
    store = ZeusDBVectorStore(dim=4)
    store.add([node("a", unit(0), {"when": "x"}, id_="a")])
    with pytest.raises(ValueError):
        store.query(VectorStoreQuery(query_embedding=[math.nan, 0.0, 0.0, 1.0]))
    with pytest.raises(ValueError):
        store.query(VectorStoreQuery(query_embedding=[1.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="top_k"):
        store.query(VectorStoreQuery(query_embedding=unit(0), similarity_top_k=70_000))
    constructed = MetadataFilter.model_construct(
        key="when", value=datetime.datetime(2026, 1, 2), operator=OP.EQ
    )
    with pytest.raises(TypeError):
        store.query(
            VectorStoreQuery(
                query_embedding=unit(0), filters=MetadataFilters(filters=[constructed])
            )
        )


# ---------------------------------------------------------------- 3.5 filters

ROWS: dict[str, dict[str, Any]] = {
    "r01": {
        "k": "abc",
        "cat": "a",
        "year": 2020,
        "tags": ["x", "y"],
        "title": "Alpha Beta",
    },
    "r02": {
        "k": "ABC xyz",
        "cat": "b",
        "year": 2021,
        "tags": ["y"],
        "title": "beta gamma",
    },
    "r03": {"k": "", "cat": "a", "year": 2022, "tags": [], "title": "Gamma"},
    "r04": {"k": None, "cat": "c", "year": 2023, "tags": ["x"], "title": "delta"},
    "r05": {"cat": "b", "year": 2024, "title": "ALPHA"},
    "r06": {
        "k": 5,
        "cat": "c",
        "year": 2025,
        "tags": ["z", "x"],
        "title": "epsilon alpha",
    },
    "r07": {"k": 5.0, "cat": "a", "year": 2026, "tags": ["y", "z"], "title": "zeta"},
    "r08": {"k": 1, "year": 2019, "tags": ["x", "y", "z"], "title": "eta"},
    "r09": {"k": 3, "cat": None, "year": 2020.5, "tags": None, "title": None},
    "r10": {"k": 0, "cat": "", "year": None, "tags": ["X"], "title": ""},
    "r11": {
        "k": ["abc", "x"],
        "cat": "a",
        "year": 2021,
        "tags": ["x", "x"],
        "title": "Zürich alpha",
    },
    "r12": {"k": [], "cat": "b", "year": -1, "tags": ["alpha"], "title": "theta"},
    "r13": {
        "k": ["x", "y", "z"],
        "cat": "c",
        "year": 2022,
        "tags": ["xy"],
        "title": "ALPHABET",
    },
    "r14": {"k": [1, 2], "cat": "a", "year": 2023, "tags": [1, 2], "title": "iota"},
    "r15": {
        "k": {"a": 1},
        "cat": "b",
        "year": 2024,
        "tags": ["y", 1],
        "title": "kappa",
    },
    "r16": {"k": "Zürich", "cat": "c", "year": 2025, "tags": ["z"], "title": "lambda"},
    "r17": {
        "k": "xyz",
        "cat": "a",
        "year": 2026,
        "tags": ["x", "z"],
        "title": "mu alpha mu",
    },
    "r18": {"k": -2.5, "cat": "b", "year": 2018, "tags": [], "title": "nu"},
    "r19": {"k": 2**53 + 1, "cat": "c", "year": 2017, "tags": ["y"], "title": "xi"},
    "r20": {"k": ["ABC"], "cat": "a", "year": 2016, "tags": ["z"], "title": "omicron"},
}
DIM = len(ROWS) + 1
QUERY = [0.1] * DIM


def row_nodes() -> list[TextNode]:
    nodes = []
    for i, (row_id, metadata) in enumerate(ROWS.items()):
        v = [0.0] * DIM
        v[i] = 1.0
        v[-1] = 0.5
        nodes.append(
            node(f"text {row_id}", v, dict(metadata), id_=row_id, ref=f"doc-{i % 3}")
        )
    return nodes


@pytest.fixture(scope="module")
def row_stores() -> tuple[ZeusDBVectorStore, SimpleVectorStore]:
    store = ZeusDBVectorStore(dim=DIM)
    store.add(row_nodes())
    simple = SimpleVectorStore()
    simple.add(row_nodes())
    return store, simple


def zeusdb_rows(
    store: ZeusDBVectorStore, filters: MetadataFilters, vector: list[float] = QUERY
) -> list[str]:
    result = store.query(
        VectorStoreQuery(query_embedding=vector, similarity_top_k=400, filters=filters)
    )
    return sorted(result.ids or [])


def simple_rows(
    simple: SimpleVectorStore, filters: MetadataFilters
) -> list[str] | None:
    try:
        result = simple.query(
            VectorStoreQuery(
                query_embedding=QUERY, similarity_top_k=100, filters=filters
            )
        )
    except TypeError:
        return None
    return sorted(result.ids or [])


def refused_by_rule(operator: FilterOperator, value: Any) -> bool:
    if operator == OP.IS_EMPTY:
        return False
    if operator == OP.TEXT_MATCH_INSENSITIVE or value is None:
        return True
    if operator in (OP.GT, OP.GTE, OP.LT, OP.LTE):
        return not isinstance(value, int | float)
    if operator in (OP.IN, OP.NIN, OP.ANY, OP.ALL):
        return not isinstance(value, list)
    if operator == OP.TEXT_MATCH:
        return not isinstance(value, str)
    return False


FILTER_VALUES: list[Any] = [
    5,
    1,
    0,
    2021,
    5.0,
    2020.5,
    "abc",
    "alpha",
    "a",
    "",
    "x",
    ["abc", "x"],
    ["x", "y"],
    ["a", "b"],
    [],
    [1, 5],
    [2021, 2022],
    [5.0],
    None,
]
FILTER_KEYS = ["k", "cat", "year", "tags", "title", "absent"]
LEAF_CASES = [
    (operator, key, value)
    for operator in FilterOperator
    for key in FILTER_KEYS
    for value in FILTER_VALUES
    if not (operator == OP.IS_EMPTY and value is not None)
]


@pytest.mark.parametrize(("operator", "key", "value"), LEAF_CASES)
def test_each_filter_selects_the_rows_simple_vector_store_selects(
    row_stores: tuple[ZeusDBVectorStore, SimpleVectorStore],
    operator: FilterOperator,
    key: str,
    value: Any,
) -> None:
    store, simple = row_stores
    filters = MetadataFilters(filters=[F(key=key, value=value, operator=operator)])
    if refused_by_rule(operator, value):
        with pytest.raises(ValueError):
            zeusdb_rows(store, filters)
        return
    rows = zeusdb_rows(store, filters)
    reference = simple_rows(simple, filters)
    if reference is not None:
        assert rows == reference


FLAT: dict[str, list[MetadataFilter | MetadataFilters]] = {
    "cat=a, year>=2021": [
        F(key="cat", value="a"),
        F(key="year", value=2021, operator=OP.GTE),
    ],
    "year>=2021, year<=2024": [
        F(key="year", value=2021, operator=OP.GTE),
        F(key="year", value=2024, operator=OP.LTE),
    ],
    "cat!=a, cat!=b": [
        F(key="cat", value="a", operator=OP.NE),
        F(key="cat", value="b", operator=OP.NE),
    ],
    "cat=a, cat=c": [F(key="cat", value="a"), F(key="cat", value="c")],
    "year<2020, cat=c": [
        F(key="year", value=2020, operator=OP.LT),
        F(key="cat", value="c"),
    ],
    "tags any [x], title text_match alpha": [
        F(key="tags", value=["x"], operator=OP.ANY),
        F(key="title", value="alpha", operator=OP.TEXT_MATCH),
    ],
    "tags is_empty, k is_empty": [
        F(key="tags", value=None, operator=OP.IS_EMPTY),
        F(key="k", value=None, operator=OP.IS_EMPTY),
    ],
    "cat nin [a], year in [2021, 2022]": [
        F(key="cat", value=["a"], operator=OP.NIN),
        F(key="year", value=[2021, 2022], operator=OP.IN),
    ],
    "one filter cat=a": [F(key="cat", value="a")],
}


@pytest.mark.parametrize(
    "condition", [FilterCondition.AND, FilterCondition.OR, FilterCondition.NOT]
)
@pytest.mark.parametrize("name", FLAT)
def test_and_or_and_not_lists_select_the_reference_rows(
    row_stores: tuple[ZeusDBVectorStore, SimpleVectorStore],
    name: str,
    condition: FilterCondition,
) -> None:
    store, simple = row_stores
    filters = MetadataFilters(filters=FLAT[name], condition=condition)
    assert zeusdb_rows(store, filters) == simple_rows(simple, filters)


def reference_holds(filters: MetadataFilters, metadata: dict[str, Any]) -> bool:
    if not filters.filters:
        return True
    held = []
    for f in filters.filters:
        if isinstance(f, MetadataFilters):
            held.append(reference_holds(f, metadata))
        else:
            single = MetadataFilters(filters=[f])
            held.append(build_metadata_filter_fn(lambda _: metadata, single)("row"))
    condition = filters.condition or FilterCondition.AND
    if condition == FilterCondition.AND:
        return all(held)
    if condition == FilterCondition.OR:
        return any(held)
    return not any(held)


M = MetadataFilters
NESTED = {
    "AND(OR(cat=a, cat=b), year>=2022)": M(
        filters=[
            M(
                filters=[F(key="cat", value="a"), F(key="cat", value="b")],
                condition=FilterCondition.OR,
            ),
            F(key="year", value=2022, operator=OP.GTE),
        ]
    ),
    "OR(AND(cat=a, year<2022), NOT(tags any [x]))": M(
        filters=[
            M(
                filters=[
                    F(key="cat", value="a"),
                    F(key="year", value=2022, operator=OP.LT),
                ]
            ),
            M(
                filters=[F(key="tags", value=["x"], operator=OP.ANY)],
                condition=FilterCondition.NOT,
            ),
        ],
        condition=FilterCondition.OR,
    ),
    "NOT(OR(cat=a, AND(year>2020, title text_match a)))": M(
        filters=[
            F(key="cat", value="a"),
            M(
                filters=[
                    F(key="year", value=2020, operator=OP.GT),
                    F(key="title", value="a", operator=OP.TEXT_MATCH),
                ]
            ),
        ],
        condition=FilterCondition.NOT,
    ),
    "AND(NOT(cat=c), NOT(k is_empty), OR(tags all [x, y], tags contains z))": M(
        filters=[
            M(filters=[F(key="cat", value="c")], condition=FilterCondition.NOT),
            M(
                filters=[F(key="k", value=None, operator=OP.IS_EMPTY)],
                condition=FilterCondition.NOT,
            ),
            M(
                filters=[
                    F(key="tags", value=["x", "y"], operator=OP.ALL),
                    F(key="tags", value="z", operator=OP.CONTAINS),
                ],
                condition=FilterCondition.OR,
            ),
        ]
    ),
    "AND(empty OR, cat=a)": M(
        filters=[M(filters=[], condition=FilterCondition.OR), F(key="cat", value="a")]
    ),
    "OR(empty AND)": M(filters=[M(filters=[])], condition=FilterCondition.OR),
    "three levels": M(
        filters=[
            M(
                filters=[
                    M(
                        filters=[F(key="cat", value="a"), F(key="cat", value="b")],
                        condition=FilterCondition.OR,
                    ),
                    F(key="year", value=2021, operator=OP.GTE),
                ]
            ),
            F(key="title", value="z", operator=OP.TEXT_MATCH),
        ],
        condition=FilterCondition.OR,
    ),
}


@pytest.mark.parametrize("name", NESTED)
def test_nested_filters_select_the_rows_of_llamaindex_leaf_rule(
    row_stores: tuple[ZeusDBVectorStore, SimpleVectorStore], name: str
) -> None:
    store, simple = row_stores
    expected = sorted(
        row_id
        for row_id in ROWS
        if reference_holds(NESTED[name], simple.data.metadata_dict[row_id])
    )
    assert zeusdb_rows(store, NESTED[name]) == expected


@pytest.mark.parametrize(
    "condition", [FilterCondition.AND, FilterCondition.OR, FilterCondition.NOT, None]
)
def test_an_empty_list_of_filters_selects_every_row(
    row_stores: tuple[ZeusDBVectorStore, SimpleVectorStore],
    condition: FilterCondition | None,
) -> None:
    store, simple = row_stores
    filters = MetadataFilters(filters=[], condition=condition)
    assert zeusdb_rows(store, filters) == simple_rows(simple, filters) == sorted(ROWS)


def test_a_bool_never_equals_a_number() -> None:
    store = ZeusDBVectorStore(dim=4)
    store.add(
        [
            node("t", unit(0), {"k": True}, id_="true"),
            node("o", unit(1), {"k": 1}, id_="one"),
        ]
    )
    cases: list[tuple[FilterOperator, Any, list[str]]] = [
        (OP.EQ, 1, ["one"]),
        (OP.NE, 1, ["true"]),
        (OP.IN, [1], ["one"]),
        (OP.NIN, [1], ["true"]),
        (OP.GT, 0, ["one"]),
    ]
    for operator, value, expected in cases:
        filters = MetadataFilters(filters=[F(key="k", value=value, operator=operator)])
        assert zeusdb_rows(store, filters, unit(0)) == expected


def test_text_match_matches_a_case_sensitive_substring_of_a_string_value() -> None:
    store = ZeusDBVectorStore(dim=4)
    store.add(
        [
            node("a", unit(0), {"t": "Alpha"}, id_="upper"),
            node("b", unit(1), {"t": "an alpha"}, id_="lower"),
            node("c", unit(2), {"t": ["alpha"]}, id_="list"),
            node("d", unit(3), {"t": "Zürich alphabet"}, id_="unicode"),
        ]
    )
    filters = MetadataFilters(
        filters=[F(key="t", value="alpha", operator=OP.TEXT_MATCH)]
    )
    result = store.query(
        VectorStoreQuery(query_embedding=unit(0), similarity_top_k=10, filters=filters)
    )
    assert sorted(result.ids or []) == ["lower", "unicode"]


def test_doc_ids_restrict_a_search_to_those_documents(
    row_stores: tuple[ZeusDBVectorStore, SimpleVectorStore],
) -> None:
    store, _ = row_stores
    result = store.query(
        VectorStoreQuery(query_embedding=QUERY, similarity_top_k=100, doc_ids=["doc-1"])
    )
    assert sorted(result.ids or []) == ["r02", "r05", "r08", "r11", "r14", "r17", "r20"]


def test_node_ids_restrict_a_search_to_those_nodes(
    row_stores: tuple[ZeusDBVectorStore, SimpleVectorStore],
) -> None:
    store, simple = row_stores
    query = VectorStoreQuery(
        query_embedding=QUERY, similarity_top_k=100, node_ids=["r01", "r05", "missing"]
    )
    assert (
        sorted(store.query(query).ids or [])
        == sorted(simple.query(query).ids or [])
        == ["r01", "r05"]
    )


def test_an_index_holding_an_index_node_retrieves_its_text_nodes_too() -> None:
    store = ZeusDBVectorStore(dim=8)
    text = TextNode(text="zeusdb text node", id_="t1")
    pointer = IndexNode(text="zeusdb pointer node", id_="i1", index_id="other")
    index = VectorStoreIndex(
        [text, pointer],
        storage_context=StorageContext.from_defaults(vector_store=store),
    )
    got = index.as_retriever(similarity_top_k=2).retrieve("zeusdb text node")
    assert sorted(type(n.node).__name__ for n in got) == ["IndexNode", "TextNode"]


def test_a_selective_filter_returns_every_match() -> None:
    store = ZeusDBVectorStore(dim=8)
    rng = np.random.default_rng(300)
    vectors = rng.normal(size=(300, 8))
    store.add(
        [
            node(
                f"n{i}",
                vectors[i].tolist(),
                {"pick": "yes" if i % 60 == 0 else "no"},
                id_=f"n{i}",
            )
            for i in range(300)
        ]
    )
    picked = MetadataFilters(filters=[F(key="pick", value="yes")])
    for k in (5, 10):
        result = store.query(
            VectorStoreQuery(
                query_embedding=vectors[7].tolist(), similarity_top_k=k, filters=picked
            )
        )
        assert sorted(result.ids or []) == ["n0", "n120", "n180", "n240", "n60"]


# ---------------------------------------------------------------- 3.6 deletion


def three_nodes() -> list[TextNode]:
    return [
        node("a1", unit(0), {"p": 1}, id_="n1", ref="docA"),
        node("a2", unit(1), {"p": 2}, id_="n2", ref="docA"),
        node("b1", unit(2), {"p": 3}, id_="n3", ref="docB"),
    ]


def test_delete_removes_every_node_of_a_document() -> None:
    store = ZeusDBVectorStore(dim=4)
    store.add(three_nodes())
    store.delete("docA")
    assert [n.node_id for n in store.get_nodes()] == ["n3"]
    store.delete("no such document")
    assert count(store) == 1


DOCUMENTS = [
    Document(text="zeusdb is a vector database", id_="docA", metadata={"src": "a"}),
    Document(text="llamaindex builds rag pipelines", id_="docB", metadata={"src": "b"}),
    Document(
        text="vector search finds similar text", id_="docC", metadata={"src": "c"}
    ),
]


def texts_of(store: ZeusDBVectorStore, ref_doc_id: str) -> list[str]:
    filters = MetadataFilters(filters=[F(key="ref_doc_id", value=ref_doc_id)])
    return [n.get_content() for n in store.get_nodes(filters=filters)]


def test_delete_ref_doc_update_ref_doc_and_refresh_ref_docs() -> None:
    store = ZeusDBVectorStore(dim=8)
    index = VectorStoreIndex.from_documents(
        DOCUMENTS, storage_context=StorageContext.from_defaults(vector_store=store)
    )
    assert count(store) == 3
    index.delete_ref_doc("docA", delete_from_docstore=True)
    assert count(store) == 2
    assert texts_of(store, "docA") == []
    index.update_ref_doc(Document(text="llamaindex changed text", id_="docB"))
    assert texts_of(store, "docB") == ["llamaindex changed text"]
    refreshed = index.refresh_ref_docs(
        [
            Document(text="vector search finds similar text", id_="docC"),
            Document(text="a new doc", id_="docD"),
        ]
    )
    assert refreshed == [True, True]
    assert count(store) == 3
    assert texts_of(store, "docD") == ["a new doc"]


def test_a_pipeline_run_again_on_a_changed_document_replaces_its_nodes() -> None:
    store = ZeusDBVectorStore(dim=8)
    docstore = SimpleDocumentStore()
    pipeline = IngestionPipeline(
        transformations=[SentenceSplitter(), EMBED],
        vector_store=store,
        docstore=docstore,
        docstore_strategy=DocstoreStrategy.UPSERTS,
    )
    pipeline.run(documents=[Document(text="alpha doc", id_="docA")])
    for text in ("alpha doc changed", "alpha doc changed twice"):
        pipeline.run(documents=[Document(text=text, id_="docA")])
        assert count(store) == 1
        assert texts_of(store, "docA") == [text]


def test_delete_nodes_removes_what_simple_vector_store_removes() -> None:
    for node_ids, filters in [
        (["n0", "n1", "n2"], MetadataFilters(filters=[F(key="g", value=0)])),
        (None, MetadataFilters(filters=[F(key="g", value=1)])),
        (["n4", "missing"], None),
        (["n0"], MetadataFilters(filters=[F(key="g", value=["0"], operator=OP.NIN)])),
    ]:
        nodes = [
            node(f"t{i}", unit(i % 4), {"g": i % 2}, id_=f"n{i}") for i in range(6)
        ]
        store = ZeusDBVectorStore(dim=4)
        store.add(nodes)
        simple = SimpleVectorStore()
        simple.add(nodes)
        store.delete_nodes(node_ids=node_ids, filters=filters)
        simple.delete_nodes(node_ids=node_ids, filters=filters)
        assert sorted(n.node_id for n in store.get_nodes()) == sorted(
            simple.data.embedding_dict
        )


def test_clear_removes_every_node() -> None:
    store = ZeusDBVectorStore(dim=4)
    store.add(three_nodes())
    store.clear()
    assert count(store) == 0
    assert store.get_nodes() == []


# ------------------------------------------------------- 3.7 saving and loading


def two_node_store(distance: str | None = None) -> ZeusDBVectorStore:
    store = ZeusDBVectorStore(dim=4, distance=distance)
    store.add(
        [
            node("s1", [1.0, 0.0, 0.0, 0.0], id_="s1"),
            node("s2", [3.0, 4.0, 0.0, 0.0], id_="s2"),
        ]
    )
    return store


def test_save_index_raises_for_a_folder_that_holds_a_users_file(tmp_path: Path) -> None:
    folder = tmp_path / "user-folder"
    folder.mkdir()
    (folder / "notes.txt").write_text("the user's notes", encoding="utf-8")
    with pytest.raises(RuntimeError):
        two_node_store().save_index(str(folder))
    assert sorted(p.name for p in folder.iterdir()) == ["notes.txt"]
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "the user's notes"


def test_save_index_raises_for_a_path_that_is_a_file(tmp_path: Path) -> None:
    target = tmp_path / "a-file.txt"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError):
        two_node_store().save_index(str(target))
    assert target.read_text(encoding="utf-8") == "x"


@pytest.mark.parametrize("distance", ["cosine", "dot", "l2", "l1"])
def test_save_index_returns_true_and_load_index_keeps_the_metric(
    tmp_path: Path, distance: str
) -> None:
    store = two_node_store(distance)
    path = str(tmp_path / f"{distance}.zdb")
    assert store.save_index(path) is True
    loaded = ZeusDBVectorStore.load_index(path)
    q = VectorStoreQuery(query_embedding=[1.0, 0.0, 0.0, 0.0], similarity_top_k=2)
    assert loaded.query(q).similarities == pytest.approx(store.query(q).similarities)
    assert loaded.client.space == distance


def test_storage_context_persist_then_from_persist_dir_reloads_the_index(
    tmp_path: Path,
) -> None:
    store = ZeusDBVectorStore(dim=8)
    index = VectorStoreIndex.from_documents(
        DOCUMENTS, storage_context=StorageContext.from_defaults(vector_store=store)
    )
    persist_dir = str(tmp_path / "storage")
    index.storage_context.persist(persist_dir=persist_dir)
    index.storage_context.persist(persist_dir=persist_dir)

    reloaded = load_index_from_storage(
        StorageContext.from_defaults(
            persist_dir=persist_dir,
            vector_store=ZeusDBVectorStore.from_persist_dir(persist_dir),
        )
    )
    assert retrieved(reloaded, "zeusdb is a vector database", 1) == [
        "zeusdb is a vector database"
    ]
    from_store = VectorStoreIndex.from_vector_store(
        ZeusDBVectorStore.from_persist_dir(persist_dir)
    )
    assert retrieved(from_store, "llamaindex builds rag pipelines", 1) == [
        "llamaindex builds rag pipelines"
    ]


def test_records_without_node_content_return_ids_alone() -> None:
    store = ZeusDBVectorStore(dim=4)
    store.client.add(
        {
            "ids": ["o1", "o2"],
            "vectors": [unit(0), unit(1)],
            "metadatas": [{"node_id": "o1"}, {"node_id": "o2"}],
        }
    )
    result = store.query(VectorStoreQuery(query_embedding=unit(0), similarity_top_k=2))
    assert result.nodes is None
    assert result.ids == ["o1", "o2"]
    with pytest.raises(ValueError, match="The record 'o1' holds no node content"):
        store.get_nodes(node_ids=["o1"])
    store.add([node("new", [0.9, 0.1, 0.0, 0.0], id_="n1")])
    with pytest.raises(ValueError, match="The records 'o1' hold no node content"):
        store.query(VectorStoreQuery(query_embedding=unit(0), similarity_top_k=2))


# ---------------------------------------------------------------- 3.8 scores

VECTORS = {
    "v1": [1.0, 0.0, 0.0, 0.0],
    "v2": [0.8, 0.6, 0.0, 0.0],
    "v3": [0.0, 1.0, 0.0, 0.0],
    "v4": [-1.0, 0.0, 0.0, 0.0],
}
Q = [1.0, 0.0, 0.0, 0.0]


def scores_by_id(store: ZeusDBVectorStore | SimpleVectorStore) -> dict[str, float]:
    result = store.query(VectorStoreQuery(query_embedding=Q, similarity_top_k=4))
    return dict(zip(result.ids or [], result.similarities or []))


@pytest.mark.parametrize("distance", ["cosine", "dot", "l2", "l1"])
def test_scores_are_higher_for_closer_matches(distance: str) -> None:
    store = ZeusDBVectorStore(dim=4, distance=distance)
    store.add([node(k, v, id_=k) for k, v in VECTORS.items()])
    scores = scores_by_id(store)
    if distance in ("cosine", "dot"):
        simple = SimpleVectorStore()
        simple.add([node(k, v, id_=k) for k, v in VECTORS.items()])
        assert scores == pytest.approx(scores_by_id(simple))
    elif distance == "l2":
        assert scores == pytest.approx(
            {
                "v1": 1.0,
                "v2": 1 / (1 + math.sqrt(0.4)),
                "v3": 1 / (1 + math.sqrt(2)),
                "v4": 1 / 3,
            }
        )
    else:
        assert scores == pytest.approx(
            {"v1": 1.0, "v2": 1 / 1.8, "v3": 1 / 3, "v4": 1 / 3}
        )
    assert sorted(scores, key=lambda k: -scores[k])[:2] == ["v1", "v2"]


@pytest.mark.parametrize("distance", ["cosine", "dot", "l2", "l1"])
def test_a_similarity_cutoff_keeps_the_closest_matches(distance: str) -> None:
    store = ZeusDBVectorStore(dim=4, distance=distance)
    index = VectorStoreIndex(
        [node(k, v, id_=k) for k, v in VECTORS.items()],
        storage_context=StorageContext.from_defaults(vector_store=store),
    )
    got = index.as_retriever(similarity_top_k=4)._retrieve(
        QueryBundle(query_str="q", embedding=Q)
    )
    kept = SimilarityPostprocessor(similarity_cutoff=0.5).postprocess_nodes(got)
    assert sorted(n.node.node_id for n in kept) == ["v1", "v2"]


def test_distance_names_the_metric_zeusdb_builds() -> None:
    for distance, space in [
        ("dot", "dot"),
        ("euclidean", "l2"),
        ("manhattan", "l1"),
        (None, "cosine"),
    ]:
        assert ZeusDBVectorStore(dim=4, distance=distance).client.space == space
    with pytest.raises(ValueError, match="Unknown distance"):
        ZeusDBVectorStore(dim=4, distance="bogus")
    with pytest.raises(ValueError, match="disagrees"):
        ZeusDBVectorStore(
            zeusdb_index=VectorDatabase().create("hnsw", dim=4, space="l2"),
            distance="cosine",
        )


# ---------------------------------------------------------------- 3.9 engine calls


def test_overwrite_false_onto_a_held_id_raises_with_the_reason() -> None:
    store = ZeusDBVectorStore(dim=4)
    store.add([node("first", unit(0), {"v": 1}, id_="same")])
    with pytest.raises(ValueError) as raised:
        store.add([node("second", unit(1), {"v": 2}, id_="same")], overwrite=False)
    assert str(raised.value).startswith(
        "ZeusDB stored 0 of 1 nodes and refused 1.\nVector same:"
    )
    assert store.get_nodes(node_ids=["same"])[0].metadata == {"v": 1}


def test_a_vector_of_the_wrong_dimension_raises_stating_what_was_stored() -> None:
    store = ZeusDBVectorStore(dim=4)
    with pytest.raises(ValueError) as raised:
        store.add(
            [
                node("wide", [1.0, 0.0, 0.0, 0.0, 0.0], id_="wide"),
                node("ok", unit(0), id_="ok"),
            ]
        )
    assert str(raised.value).startswith(
        "ZeusDB stored 1 of 2 nodes and refused 1.\nVector wide:"
    )


def test_a_node_with_no_embedding_raises() -> None:
    store = ZeusDBVectorStore(dim=4)
    with pytest.raises(
        ValueError, match="The embedding of node 0, id 'nv', is missing"
    ):
        store.add([TextNode(text="no vector", id_="nv"), node("ok", unit(0), id_="ok")])
    assert count(store) == 0


def test_a_vector_store_index_reads_text_from_the_store_alone() -> None:
    store = ZeusDBVectorStore(dim=8)
    index = VectorStoreIndex.from_documents(
        DOCUMENTS, storage_context=StorageContext.from_defaults(vector_store=store)
    )
    assert index.index_struct.nodes_dict == {}
    assert index.docstore.docs == {}
    assert retrieved(index, "zeusdb is a vector database", 1) == [
        "zeusdb is a vector database"
    ]
    response = index.as_query_engine(similarity_top_k=1).query(
        "zeusdb is a vector database"
    )
    assert "zeusdb is a vector database" in str(response)
    from_store = VectorStoreIndex.from_vector_store(store)
    assert retrieved(from_store, "llamaindex builds rag pipelines", 1) == [
        "llamaindex builds rag pipelines"
    ]
    nodes = asyncio.run(
        store.aget_nodes(filters=MetadataFilters(filters=[F(key="src", value="c")]))
    )
    assert [n.get_content() for n in nodes] == ["vector search finds similar text"]


def test_fewer_records_than_k_returns_every_record() -> None:
    store = ZeusDBVectorStore(dim=4)
    store.add([node("only", unit(0), id_="only")])
    result = store.query(VectorStoreQuery(query_embedding=unit(0), similarity_top_k=5))
    assert result.ids == ["only"]


# ---------------------------------------------------------------- 3.10 logging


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


def test_refusals_log_no_error_record(zeusdb_log: pytest.LogCaptureFixture) -> None:
    store = ZeusDBVectorStore(dim=4)
    with pytest.raises(ValueError):
        store.add(
            [node("bad", unit(0), {"when": datetime.date(2026, 1, 2)}, id_="bad")]
        )
    store.add([node("held", unit(0), id_="held")])
    with pytest.raises(ValueError):
        store.add([node("held", unit(1), id_="held")], overwrite=False)
    with pytest.raises(ValueError):
        store.query(
            VectorStoreQuery(query_embedding=unit(0), mode=VectorStoreQueryMode.SVM)
        )
    assert [
        r.getMessage() for r in zeusdb_log.records if r.levelno >= logging.ERROR
    ] == []


def test_a_failed_search_logs_one_error_record_and_no_vector(
    zeusdb_log: pytest.LogCaptureFixture,
) -> None:
    store = ZeusDBVectorStore(dim=4)
    store.add([node("a", unit(0), id_="a")])
    with pytest.raises(ValueError):
        store.query(VectorStoreQuery(query_embedding=[0.123456789, 0.987654321, 0.5]))
    errors = [r for r in zeusdb_log.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    for record in zeusdb_log.records:
        assert "0.123456789" not in repr(vars(record))
