"""V2 anchor, neighbour and chunk selection policy."""

from __future__ import annotations

from pathlib import Path

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from ._helpers import (
    _expansion_fixture,
    _graph_fixture,
    _Harness,
)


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


def test_artifact_order_does_not_change_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pools = []
    for reverse in (False, True):
        fixture = _expansion_fixture(tmp_path / str(reverse), 40, reverse=reverse)
        harness = _Harness(monkeypatch, fixture)
        harness.retrieve()
        pools.append(harness.reranker.candidates)
    assert pools[0] == pools[1]
