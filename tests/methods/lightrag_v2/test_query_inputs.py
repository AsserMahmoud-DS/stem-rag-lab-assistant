"""V2 query and chunk embedding validation, seeding depths and caching."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from llama_index.core.llms import MockLLM
from llama_index.core.vector_stores import SimpleVectorStore

from stem_rag_lab_assistant.config import RAGConfig
from stem_rag_lab_assistant.methods import lightrag_hybrid as method

from ._helpers import (
    _CountingEmbed,
    _expansion_fixture,
    _FixedRetriever_lr_v2,
    _Harness,
)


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


def test_seeder_has_private_bm25_and_original_seed_depths(monkeypatch: pytest.MonkeyPatch) -> None:
    depths: list[int] = []
    bm25 = _FixedRetriever_lr_v2([])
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
