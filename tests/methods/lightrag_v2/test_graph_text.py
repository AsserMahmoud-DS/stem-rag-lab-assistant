"""V2 graph-text construction and empty or degenerate evidence cases."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from stem_rag_lab_assistant.methods import common
from stem_rag_lab_assistant.methods import lightrag_hybrid as method

from ._helpers import (
    _expansion_fixture,
    _graph_fixture,
    _Harness,
)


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
