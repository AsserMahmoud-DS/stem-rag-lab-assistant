"""V2 retrieval policy regressions using small persisted graph/vector fixtures."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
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
from stem_rag_lab_assistant.methods import common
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


class _FixedRetriever(BaseRetriever):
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
                 _FixedRetriever([NodeWithScore(node=seed, score=1.0)])],
                similarity_top_k=10, num_queries=1, mode="reciprocal_rerank",
                use_async=False, llm=MockLLM(),
            )
        else:
            retriever = _FixedRetriever(seeds)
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


def test_cosine_anchor_selection_overrides_alphabetical_cutoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _expansion_fixture(tmp_path)
    harness = _Harness(monkeypatch, fixture)
    result = harness.retrieve()
    assert harness.anchor_order == ["Z"] + [f"A{i:02}" for i in range(13)]
    assert harness.relation_anchors == [set(harness.anchor_order)]
    assert "Unlinked" not in harness.anchor_order
    assert result["entities_matched"] == 16
    assert result["seed_chunks"][0]["score"] == pytest.approx(2 / 60)


def test_anchor_cosine_ties_use_supporting_rrf_then_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    names = [f"A{i:02}" for i in range(15)] + ["Z"]
    sources = {name: ["low"] for name in names}
    sources["Z"] = ["high", "low"]
    fixture = _graph_fixture(tmp_path, {name: [1, 0] for name in names}, sources)
    seeds = [NodeWithScore(node=TextNode(id_="low", text="low"), score=0.01),
             NodeWithScore(node=TextNode(id_="high", text="high"), score=0.02)]
    harness = _Harness(monkeypatch, fixture, seeds=seeds)
    harness.retrieve()
    assert harness.anchor_order == ["Z"] + [f"A{i:02}" for i in range(13)]


@pytest.mark.parametrize("relation_count", [1, 40])
def test_capped_neighbours_and_parallel_all_incident_relations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relation_count: int,
) -> None:
    fixture = _expansion_fixture(tmp_path, relation_count)
    harness = _Harness(monkeypatch, fixture)
    result = harness.retrieve()
    ids = [chunk["chunk_id"] for chunk in harness.reranker.candidates]
    assert harness.neighbour_order == ["N_Z", "N_B"]
    assert not any(cid.startswith("N_A_") for cid in ids)
    assert "relation_00" in ids
    assert not any(cid.endswith("_a") for cid in ids)
    if relation_count == 1:
        assert ids == ["N_B_m", "N_B_z", "N_Z_m", "N_Z_z", "relation_00", "relation_b", "relation_z", "seed"]
    else:
        expected = ["N_B_z", "N_Z_z"] + [f"relation_{i:02}" for i in range(26)]
        assert ids == expected
        assert "seed" not in [chunk["chunk_id"] for chunk in result["all_chunks"]]
    assert result["pool_size"] == len(ids) <= 28
    assert len(result["all_chunks"]) == min(10, len(ids))
    ranked_ids = [chunk["chunk_id"] for chunk in result["all_chunks"]]
    assert result["expanded_chunk_ids"] == [cid for cid in ranked_ids if cid != "seed"]
    assert result["relation_expanded_chunk_ids"] == [cid for cid in ranked_ids if cid.startswith("relation_")]
    assert set(result) == {"all_chunks", "graph_text", "seed_chunks", "pool_size", "expanded_chunk_ids",
                           "relation_expanded_chunk_ids", "entities_matched", "retrieval_ms", "rerank_ms"}


def test_neighbour_ties_use_entity_cosine_then_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _expansion_fixture(tmp_path)
    fixture.change_vector("vdb_entities.json", "entity_name", "N_B", [1, 0])
    harness = _Harness(monkeypatch, fixture)
    harness.retrieve()
    assert harness.neighbour_order == ["N_B", "N_Z"]


def test_overlap_consumes_source_slots_without_backfill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entities = {"Z": [1, 0], "N_A": [1, 0], "N_B": [1, 0]}
    sources = {"Z": ["seed"], "N_A": ["seed", "shared", "novel_a"], "N_B": ["seed", "shared", "novel_b"]}
    edges = {("Z", "N_A"): [1, 0], ("Z", "N_B"): [1, 0]}
    relation_sources = {pair: ["seed"] for pair in edges}
    vectors = {"seed": [1, 0], "shared": [1, 0], "novel_a": [0.6, 0.8], "novel_b": [0.6, 0.8]}
    fixture = _graph_fixture(tmp_path, entities, sources, edges, relation_sources, vectors)
    harness = _Harness(monkeypatch, fixture)
    result = harness.retrieve()
    assert [chunk["chunk_id"] for chunk in harness.reranker.candidates] == ["seed", "shared"]
    assert result["expanded_chunk_ids"] == ["shared"]
    assert result["relation_expanded_chunk_ids"] == ["seed"]


def test_repeat_queries_reuse_graph_cache_without_mutating_embeddings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _expansion_fixture(tmp_path, 40)
    harness = _Harness(monkeypatch, fixture, graph_text=True)
    before = copy.deepcopy(fixture.chunk_vectors)
    first = harness.retrieve()
    cached = fixture.store._entity_vectors
    second = harness.retrieve()
    assert harness.embed.calls == 2
    assert fixture.store._entity_vectors is cached
    assert fixture.chunk_vectors == before
    for field in ("all_chunks", "seed_chunks", "graph_text", "expanded_chunk_ids", "relation_expanded_chunk_ids"):
        assert first[field] == second[field]


def test_artifact_order_does_not_change_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pools = []
    for reverse in (False, True):
        fixture = _expansion_fixture(tmp_path / str(reverse), 40, reverse=reverse)
        harness = _Harness(monkeypatch, fixture)
        harness.retrieve()
        pools.append(harness.reranker.candidates)
    assert pools[0] == pools[1]


@pytest.mark.parametrize("oversized", [False, True])
@pytest.mark.parametrize("relation_scores_differ", [False, True])
def test_graph_text_uses_ranked_final_evidence_and_induced_relations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, oversized: bool, relation_scores_differ: bool,
) -> None:
    fixture = _expansion_fixture(tmp_path, reverse=True)
    if relation_scores_differ:
        fixture.change_vector("vdb_entities.json", "entity_name", "N_A", [0.1, 1])
        fixture.change_vector("vdb_relationships.json", "tgt_id", "N_B", [0, 1])
    if oversized:
        fixture.store._entity_nodes["N_Z"]["description"] = "X" * 24000
    harness = _Harness(monkeypatch, fixture, graph_text=True)
    captured: dict[str, Any] = {}

    def capture_budget(entities: list, relations: list, **kwargs: Any) -> str:
        captured.update(entities=entities, relations=relations, kwargs=kwargs)
        return common.budget_graph_text(entities, relations, **kwargs)

    monkeypatch.setattr(method, "budget_graph_text", capture_budget)
    result = harness.retrieve()
    names = [name for name, _ in captured["entities"]]
    assert names[:3] == ["N_Z", "Z", "N_B"]
    assert names[3:] == [f"A{i:02}" for i in range(15)]
    assert "N_A" not in names and "Unlinked" not in names
    pairs = [tuple(sorted((src, dst))) for src, dst, _ in captured["relations"]]
    assert pairs == ([("N_Z", "Z"), ("N_B", "Z")] if relation_scores_differ
                     else [("N_B", "Z"), ("N_Z", "Z")])
    assert captured["kwargs"] == {"skip_unfitting": True}
    assert ("- N_Z: N_Z" in result["graph_text"]) is not oversized
    assert "- Z: Z" in result["graph_text"] and "- N_B: N_B" in result["graph_text"]
    assert "N_Z -> Z" in result["graph_text"] or "Z -> N_Z" in result["graph_text"]
    assert harness.embed.calls == 1


@pytest.mark.parametrize("bad_text", [None, "", "   "])
def test_missing_candidate_text_fails_instead_of_shrinking_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_text: str | None,
) -> None:
    harness = _Harness(monkeypatch, _expansion_fixture(tmp_path))
    def texts(ids: set[str]) -> dict[str, str]:
        out = {cid: cid for cid in ids}
        if bad_text is None:
            out.pop("relation_00")
        else:
            out["relation_00"] = bad_text
        return out
    monkeypatch.setattr(method, "load_chunk_texts", texts)
    with pytest.raises(ValueError, match="missing or empty chunk text"):
        harness.retrieve()


def test_no_graph_matches_still_returns_seed_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _graph_fixture(tmp_path, {"Unlinked": [1, 0]}, {"Unlinked": ["unlinked"]})
    harness = _Harness(monkeypatch, fixture, graph_text=True)
    result = harness.retrieve()
    assert [chunk["chunk_id"] for chunk in result["all_chunks"]] == ["seed"]
    assert result["entities_matched"] == 0 and result["graph_text"] == ""


def test_empty_seed_results_return_empty_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(monkeypatch, _expansion_fixture(tmp_path), graph_text=True, seeds=[])
    result = harness.retrieve()
    assert result["all_chunks"] == [] and result["pool_size"] == 0
    assert result["graph_text"] == "" and result["entities_matched"] == 0


def test_seeder_has_private_bm25_and_original_seed_depths(monkeypatch: pytest.MonkeyPatch) -> None:
    depths: list[int] = []
    bm25 = _FixedRetriever([])
    monkeypatch.setattr(method, "_LH_V2_SEED_RETRIEVER", None)
    monkeypatch.setattr(method, "_CFG", RAGConfig())
    monkeypatch.setattr(method, "get_vector_store", SimpleVectorStore)
    monkeypatch.setattr(method, "get_embed_model", _CountingEmbed)
    monkeypatch.setattr(method, "get_answer_llm", MockLLM)
    monkeypatch.setattr(method, "get_bm25_retriever_at", lambda k: depths.append(k) or bm25)
    retriever = method._get_lh_v2_seed_retriever()
    assert depths == [6] and retriever._retrievers[1] is bm25
    assert retriever._retrievers[0]._top_k == 6
    assert retriever.similarity_top_k == 10 and retriever.num_queries == 1


@pytest.mark.parametrize("bad_vector", [[0, 0], [float("nan"), 1], [float("inf"), 1]])
@pytest.mark.parametrize("filename", ["vdb_entities.json", "vdb_relationships.json"])
def test_graph_vector_validation_is_lazy_and_rejects_invalid_norms(
    tmp_path: Path, filename: str, bad_vector: list[float],
) -> None:
    fixture = _expansion_fixture(tmp_path)
    field, name = ("entity_name", "Z") if filename == "vdb_entities.json" else ("tgt_id", "N_A")
    fixture.change_vector(filename, field, name, bad_vector)
    assert fixture.store.get_entities_for_chunks(["seed"])
    with pytest.raises(ValueError, match="embedding"):
        fixture.store.validate_embeddings(2)
    assert fixture.store._vector_dim is None


@pytest.mark.parametrize("corruption", ["dimension", "matrix_length", "base64", "unknown_id", "duplicate_id", "missing_field"])
def test_corrupt_entity_vector_artifacts_fail_before_caching(tmp_path: Path, corruption: str) -> None:
    fixture = _expansion_fixture(tmp_path)
    path = tmp_path / "vdb_entities.json"
    data = json.loads(path.read_text())
    if corruption == "dimension":
        data["embedding_dim"] = 3
    elif corruption == "matrix_length":
        data["matrix"] = base64.b64encode(b"short").decode()
    elif corruption == "base64":
        data["matrix"] = "invalid@base64"
    elif corruption == "unknown_id":
        data["data"][0]["entity_name"] = "UNKNOWN"
    elif corruption == "duplicate_id":
        data["data"][0] = data["data"][1]
    else:
        del data["data"][0]["entity_name"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        fixture.store.validate_embeddings(2)
    assert fixture.store._vector_dim is None


def test_unknown_relation_endpoints_are_rejected(tmp_path: Path) -> None:
    fixture = _expansion_fixture(tmp_path)
    path = tmp_path / "vdb_relationships.json"
    data = json.loads(path.read_text())
    data["data"][0]["src_id"] = "UNKNOWN"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unique edges"):
        fixture.store.validate_embeddings(2)


@pytest.mark.parametrize("filename", ["kv_store_entity_chunks.json", "kv_store_relation_chunks.json"])
def test_missing_mappings_fail_for_v2_but_not_legacy_lookups(tmp_path: Path, filename: str) -> None:
    fixture = _expansion_fixture(tmp_path)
    (tmp_path / filename).unlink()
    store = LightRAGGraphStore(tmp_path)
    assert store.get_entity_descriptions(["Z"]) == [("Z", "Z")]
    with pytest.raises(FileNotFoundError, match="Required v2 graph mapping"):
        store.validate_embeddings(2)


def test_graph_vectors_are_cached_readonly_with_canonical_edge_ids(tmp_path: Path) -> None:
    fixture = _expansion_fixture(tmp_path)
    query = np.array([2, 0], dtype=np.float32)
    assert fixture.store.score_entities(query, ["Z", "Z"]) == {"Z": 1.0}
    assert fixture.store.score_relations(query, [("N_B", "Z"), ("Z", "N_B")]) == {("N_B", "Z"): 1.0}
    assert query.tolist() == [2, 0]
    assert all(not v.flags.writeable for v in fixture.store._entity_vectors.values())
    assert all(not v.flags.writeable for v in fixture.store._relation_vectors.values())
    (tmp_path / "vdb_entities.json").unlink()
    assert fixture.store.score_entities(query, ["Z"]) == {"Z": 1.0}
    with pytest.raises(ValueError, match="dimension"):
        fixture.store.validate_embeddings(3)


@pytest.mark.parametrize("embedding", [[0, 0], [float("nan"), 1], [1, 0, 0]])
def test_invalid_query_embeddings_fail_before_seeding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, embedding: list[float],
) -> None:
    harness = _Harness(monkeypatch, _expansion_fixture(tmp_path))
    monkeypatch.setattr(harness.embed, "get_query_embedding", lambda query: embedding)
    with pytest.raises(ValueError, match="Query embedding"):
        harness.retrieve()
    assert harness.anchor_order == [] and harness.reranker.candidates == []


def test_chunk_cosine_ties_cache_and_embedding_immutability(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = {"z": [2, 0], "a": [1, 0]}
    monkeypatch.setattr(method, "get_vector_store", lambda: SimpleNamespace(
        _data=SimpleNamespace(embedding_dict=vectors),
    ))
    cache: dict[str, float] = {}
    assert method._cosine_pool_rank(np.array([1, 0]), ["z", "a", "z"], 2, cache) == ["a", "z"]
    assert vectors == {"z": [2, 0], "a": [1, 0]}
    assert cache == {"a": 1.0, "z": 1.0}


@pytest.mark.parametrize("vector", [None, [0, 0], [float("nan"), 1], [1, 0, 0]])
def test_missing_or_invalid_chunk_embeddings_fail(monkeypatch: pytest.MonkeyPatch, vector: list[float] | None) -> None:
    embeddings = {} if vector is None else {"chunk": vector}
    monkeypatch.setattr(method, "get_vector_store", lambda: SimpleNamespace(
        _data=SimpleNamespace(embedding_dict=embeddings),
    ))
    with pytest.raises(ValueError, match="embedding"):
        method._cosine_pool_rank(np.array([1, 0]), ["chunk"], 2, {})


@pytest.mark.integration
@pytest.mark.skipif(os.getenv("RUN_RETRIEVAL_SMOKE") != "1", reason="set RUN_RETRIEVAL_SMOKE=1 for cached-model retrieval")
def test_v2_real_model_retrieval_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """One fixed query with actual BGE, BM25, graph and CE; no answer/judge calls."""
    from stem_rag_lab_assistant import resources

    root = Path(__file__).resolve().parents[1]
    protected = [root / "chunks.json", root / "dataset/questions_dataset/dataset.json", root / "images.json"]
    for directory in (root / "lightrag_data", root / "storage"):
        protected.extend(path for path in directory.rglob("*") if path.is_file())
    protected.extend((root / "src/stem_rag_lab_assistant/evaluation").glob("results_*.json"))
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    embed = resources.get_embed_model()
    calls = []

    class TrackedEmbed:
        def get_query_embedding(self, query: str) -> list[float]:
            calls.append(query)
            return embed.get_query_embedding(query)

    monkeypatch.setattr(method, "get_embed_model", TrackedEmbed)
    monkeypatch.setattr(method, "get_answer_llm", MockLLM)
    monkeypatch.setattr(method, "_LH_V2_SEED_RETRIEVER", None)
    query = "How does a Wheatstone bridge work for measuring an unknown resistance?"
    result = method.lightrag_hybrid_v2_retrieve(query)
    ids = [chunk["chunk_id"] for chunk in result["all_chunks"]]
    assert calls == [query]
    assert len(ids) == len(set(ids)) and 0 < len(ids) <= 10
    assert len(ids) <= result["pool_size"] <= 28
    assert len(result["seed_chunks"]) <= 10
    assert result["graph_text"] and all(chunk["text"].strip() for chunk in result["all_chunks"])
    scores = [chunk["rerank_score"] for chunk in result["all_chunks"]]
    assert scores == sorted(scores, reverse=True)
    assert all(np.isfinite(score) for score in scores)
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    print(json.dumps({"seed_chunks": len(result["seed_chunks"]), "pre_ce_candidates": result["pool_size"],
                      "final_chunks": len(ids), "entities_matched": result["entities_matched"],
                      "graph_text_chars": len(result["graph_text"]), "chunk_ids": ids}))
