"""Opt-in V2 retrieval smoke test with real cached models."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from llama_index.core.llms import MockLLM

from stem_rag_lab_assistant.methods import lightrag_hybrid as method


@pytest.mark.integration
@pytest.mark.skipif(os.getenv("RUN_RETRIEVAL_SMOKE") != "1", reason="set RUN_RETRIEVAL_SMOKE=1 for cached-model retrieval")
def test_v2_real_model_retrieval_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """One fixed query with actual BGE, BM25, graph and CE; no answer/judge calls."""
    from stem_rag_lab_assistant import resources

    root = Path(__file__).resolve().parents[3]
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
