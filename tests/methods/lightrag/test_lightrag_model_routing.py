"""Exercise LightRAG's real insert and keyword paths with no provider calls."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import groq
import numpy as np
from lightrag import LightRAG
from lightrag.base import EmbeddingFunc
from lightrag.utils import Tokenizer


class _ByteTokenizer:
    def encode(self, content: str) -> list[int]:
        return list(content.encode())

    def decode(self, tokens: list[int]) -> str:
        return bytes(tokens).decode(errors="replace")


def test_native_insert_and_query_use_their_configured_models(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")

    async def embed(texts):
        return np.ones((len(texts), 4), dtype=np.float32)

    async def rerank(query, documents, top_n=None):
        return [{"index": i, "relevance_score": 1.0} for i in range(len(documents))][:top_n]

    # Load an isolated adapter with fake GPU dependencies, keeping native LightRAG real.
    monkeypatch.setitem(sys.modules, "stem_rag_lab_assistant.resources", SimpleNamespace(
        get_embed_model=lambda: None,
    ))
    monkeypatch.setitem(sys.modules, "stem_rag_lab_assistant.index.reranker", SimpleNamespace(
        lightrag_rerank_func=rerank, reset_rerank_stats=lambda: None, last_rerank_doc_counts=list,
    ))
    path = Path(__file__).resolve().parents[3] / "src/stem_rag_lab_assistant/methods/lightrag_baseline.py"
    spec = importlib.util.spec_from_file_location("test_lightrag_routing_adapter", path)
    assert spec is not None and spec.loader is not None
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)

    chunks = tmp_path / "chunks.json"
    chunks.write_text(json.dumps({"docs": {"doc": {"chunks": [
        {"chunk_id": "doc::ch_00001", "text": "An ammeter measures current."},
    ]}}}), encoding="utf-8")
    monkeypatch.setattr(adapter, "_CHUNKS_JSON_PATH", chunks)
    monkeypatch.setattr(adapter, "_LIGHTRAG_WORKING_DIR", tmp_path / "graph")
    monkeypatch.setattr(adapter, "_CFG", replace(
        adapter._CFG,
        extraction_llm_model="qwen/routing-test-extract",
        lightrag_llm_model="openai/gpt-oss-routing-test-keywords",
    ))
    monkeypatch.setattr(adapter, "_build_embedding_func", lambda: EmbeddingFunc(
        embedding_dim=4, func=embed, max_token_size=8192, model_name="stub-embedding",
    ))
    monkeypatch.setattr(adapter, "LightRAG", lambda **kwargs: LightRAG(
        **kwargs, workspace=tmp_path.name, tokenizer=Tokenizer("test", _ByteTokenizer()),
        entity_extract_max_gleaning=0, entity_extraction_use_json=False,
    ))
    monkeypatch.setenv("LIGHTRAG_ENABLE_LLM_CACHE", "false")
    monkeypatch.setenv("GROQ_API_KEY", "test-only")

    calls = []

    async def complete(*, model, messages, reasoning_effort, **kwargs):
        keyword = any("high_level_keywords" in item["content"] for item in messages)
        calls.append(("keyword" if keyword else "extract", model, reasoning_effort))
        content = (
            '{"high_level_keywords":["measurement"],"low_level_keywords":["ammeter"]}'
            if keyword else
            "entity<|#|>ammeter<|#|>object<|#|>An instrument that measures current.\n<|COMPLETE|>"
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr(groq, "AsyncGroq", lambda **kwargs: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=complete)),
    ))

    async def exercise():
        rag = await adapter._init_lightrag()
        try:
            chunks = await adapter._lightrag_retrieve_async("What does an ammeter measure?")
            assert [chunk["chunk_id"] for chunk in chunks] == ["doc::ch_00001"]
        finally:
            await rag.finalize_storages()

    asyncio.run(exercise())

    assert {(model, effort) for role, model, effort in calls if role == "extract"} == {
        ("qwen/routing-test-extract", "none"),
    }
    assert [call[1:] for call in calls if call[0] == "keyword"] == [
        ("openai/gpt-oss-routing-test-keywords", "low"),
    ]
