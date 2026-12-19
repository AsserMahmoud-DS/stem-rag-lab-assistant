"""Shared builders and harness for the V2 retrieval tests (not collected by pytest)."""

from __future__ import annotations

import base64
import copy
import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import networkx as nx
import numpy as np
import pytest
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.llms import MockLLM
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.core.vector_stores import SimpleVectorStore

from stem_rag_lab_assistant.config import RAGConfig
from stem_rag_lab_assistant.index.fusion import RRFRetriever
from stem_rag_lab_assistant.index.lightrag_graph_store import LightRAGGraphStore
from stem_rag_lab_assistant.index.vector_store import VectorRetriever
from stem_rag_lab_assistant.methods import lightrag_hybrid as method


def _write_vectors(path: Path, records: list[dict[str, Any]], vectors: list[list[float]]) -> None:
    matrix = np.asarray(vectors, dtype=np.float32).reshape(len(records), 2)
    path.write_text(json.dumps({
        "embedding_dim": 2,
        "data": records,
        "matrix": base64.b64encode(matrix.tobytes()).decode(),
    }), encoding="utf-8")


@dataclass
class _GraphFixture:
    directory: Path
    store: LightRAGGraphStore
    chunk_vectors: dict[str, list[float]]

    def change_vector(self, filename: str, field: str, value: str, vector: list[float]) -> None:
        """Change a synthetic artifact before the adapter's lazy vector load."""
        path = self.directory / filename
        data = json.loads(path.read_text())
        matrix = np.frombuffer(base64.b64decode(data["matrix"]), dtype=np.float32).reshape(-1, 2).copy()
        for index, record in enumerate(data["data"]):
            if record[field] == value:
                matrix[index] = vector
        data["matrix"] = base64.b64encode(matrix.tobytes()).decode()
        path.write_text(json.dumps(data), encoding="utf-8")


def _graph_fixture(
    directory: Path,
    entity_vectors: dict[str, list[float]],
    sources: dict[str, list[str]],
    relation_vectors: dict[tuple[str, str], list[float]] | None = None,
    relation_sources: dict[tuple[str, str], list[str]] | None = None,
    chunk_vectors: dict[str, list[float]] | None = None,
    *,
    reverse: bool = False,
) -> _GraphFixture:
    directory.mkdir(parents=True, exist_ok=True)
    relation_vectors = relation_vectors or {}
    relation_sources = relation_sources or {}
    graph = nx.Graph()
    names = list(entity_vectors)
    pairs = list(relation_vectors)
    if reverse:
        names.reverse()
        pairs.reverse()
    for name in names:
        graph.add_node(
            name, entity_id=name, description=name,
            source_id="<SEP>".join(cid + "-chunk-000" for cid in sources[name]),
        )
    for src, dst in pairs:
        graph.add_edge(src, dst, description=src + dst)
    nx.write_graphml(graph, directory / "graph_chunk_entity_relation.graphml")
    (directory / "kv_store_entity_chunks.json").write_text(json.dumps({
        name: {"chunk_ids": [cid + "-chunk-000" for cid in ids]}
        for name, ids in sources.items()
    }), encoding="utf-8")
    (directory / "kv_store_relation_chunks.json").write_text(json.dumps({
        "<SEP>".join(pair): {"chunk_ids": [cid + "-chunk-000" for cid in ids]}
        for pair, ids in relation_sources.items()
    }), encoding="utf-8")
    _write_vectors(directory / "vdb_entities.json",
                   [{"entity_name": name} for name in names],
                   [entity_vectors[name] for name in names])
    _write_vectors(directory / "vdb_relationships.json",
                   [{"src_id": src, "tgt_id": dst} for src, dst in pairs],
                   [relation_vectors[pair] for pair in pairs])
    return _GraphFixture(directory, LightRAGGraphStore(directory), chunk_vectors or {})


def _expansion_fixture(directory: Path, relation_count: int = 1, *, reverse: bool = False) -> _GraphFixture:
    anchors = [f"A{i:02}" for i in range(15)] + ["Z"]
    neighbours = ["N_A", "N_B", "N_Z"]
    sources = {name: ["seed"] for name in anchors}
    sources.update({name: [name + suffix for suffix in ("_a", "_m", "_z")] for name in neighbours})
    sources["Unlinked"] = ["unlinked"]
    entities = {name: [0, 1] for name in anchors}
    entities.update({"Z": [1, 0], "N_A": [1, 0], "N_B": [0.5, 1], "N_Z": [1, 0], "Unlinked": [1, 0]})
    edges = {("Z", "N_A"): [0, 1], ("Z", "N_B"): [1, 0], ("Z", "N_Z"): [1, 0]}
    relations = {
        ("Z", "N_A"): [f"relation_{i:02}" for i in range(relation_count)],
        ("Z", "N_B"): ["relation_b"],
        ("Z", "N_Z"): ["relation_z"],
    }
    vectors = {"seed": [0, 1], "unlinked": [1, 0]}
    for name in neighbours:
        vectors.update({name + "_a": [-1, 0], name + "_m": [0.6, 0.8], name + "_z": [1, 0]})
    for ids in relations.values():
        vectors.update({cid: [1, 0] for cid in ids})
    return _graph_fixture(directory, entities, sources, edges, relations, vectors, reverse=reverse)


class _CountingEmbed:
    def __init__(self) -> None:
        self.calls = 0

    def get_query_embedding(self, query: str) -> list[float]:
        self.calls += 1
        return [2.0, 0.0]


class _FixedRetriever_lr_v2(BaseRetriever):
    def __init__(self, nodes: list[NodeWithScore]) -> None:
        super().__init__()
        self._nodes = nodes

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return copy.deepcopy(self._nodes)


class _RecordingReranker:
    def __init__(self) -> None:
        self.candidates: list[dict[str, Any]] = []

    def rerank(self, query: str, chunks: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
        self.candidates = copy.deepcopy(chunks)
        return [{**chunk, "rerank_score": float(len(chunks) - rank)}
                for rank, chunk in enumerate(chunks[:top_n])]


class _Harness:
    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, fixture: _GraphFixture,
        *, graph_text: bool = False, seeds: list[NodeWithScore] | None = None,
    ) -> None:
        self.embed = _CountingEmbed()
        self.reranker = _RecordingReranker()
        self.anchor_order: list[str] = []
        self.neighbour_order: list[str] = []
        self.relation_anchors: list[set[str]] = []
        self.fixture = fixture
        monkeypatch.setattr(method, "_CFG", replace(
            RAGConfig(), embedding_dim=2, lh_include_graph_text=graph_text,
        ))
        if seeds is None:
            seed = TextNode(id_="seed", text="seed", embedding=[1, 0], metadata={"_text": "seed"})
            dense_store = SimpleVectorStore()
            dense_store.add([seed])
            retriever = RRFRetriever(
                [VectorRetriever(dense_store, self.embed, top_k=6),
                 _FixedRetriever_lr_v2([NodeWithScore(node=seed, score=1.0)])],
                similarity_top_k=10, num_queries=1, mode="reciprocal_rerank",
                use_async=False, llm=MockLLM(),
            )
        else:
            retriever = _FixedRetriever_lr_v2(seeds)
        original_neighbours = fixture.store.get_neighbours
        original_sources = fixture.store.get_source_chunks
        original_relations = fixture.store.expand_relations

        def neighbours(name: str) -> list[str]:
            self.anchor_order.append(name)
            return original_neighbours(name)

        def source_chunks(name: str) -> list[str]:
            self.neighbour_order.append(name)
            return original_sources(name)

        def relations(names: set[str]) -> set[str]:
            self.relation_anchors.append(set(names))
            return original_relations(names)

        monkeypatch.setattr(fixture.store, "get_neighbours", neighbours)
        monkeypatch.setattr(fixture.store, "get_source_chunks", source_chunks)
        monkeypatch.setattr(fixture.store, "expand_relations", relations)
        monkeypatch.setattr(method, "get_lightrag_graph_store", lambda: fixture.store)
        monkeypatch.setattr(method, "get_embed_model", lambda: self.embed)
        monkeypatch.setattr(method, "_get_lh_v2_seed_retriever", lambda: retriever)
        monkeypatch.setattr(method, "get_vector_store", lambda: SimpleNamespace(
            _data=SimpleNamespace(embedding_dict=fixture.chunk_vectors),
        ))
        monkeypatch.setattr(method, "load_chunk_texts", lambda ids: {cid: cid for cid in ids})
        monkeypatch.setattr(method, "get_reranker", lambda: self.reranker)
        monkeypatch.setattr(method, "get_answer_llm", lambda: pytest.fail("Retrieval called the answer LLM"))

    def retrieve(self) -> dict[str, Any]:
        return method.lightrag_hybrid_v2_retrieve("query")
