# Dataflow — Iteration 2

End-to-end flow from ECE PDFs → judged answers across the four
RAG methods in the [Iteration 2 report](system_report.md).
Cross-component links live in `docs/references.md`, not inline in code.

> **Evaluated set (iter-2):** `naive_ce`, `hybrid_ce`, `lightrag_hybrid_v2`
> (the contribution), `lightrag_ce` (native baseline). All four share the same
> embedding model, answer model, answer prompt, cross-encoder and a final
> budget of **10 chunks**. `plans/roadmap.md` is authoritative on conflict.

## 1. Offline flow (once per corpus version)

```
                            ┌───────────────────────┐
                            │  dataset/*.pdf (×15)  │   two related ECE courses
                            └──────────┬────────────┘
                                       │  OpenDataLoader hybrid
                                       │  (local Java + Docling backend)
                                       ▼
                            ┌───────────────────────┐
                            │  loaded_data/*.json   │   element tree:
                            │  (per document)       │   {paragraph, heading,
                            └──────────┬────────────┘    caption, table, list,
                                       │                 image, …} + bbox + page
                                       ▼
                         ┌──────────────────────────┐
                         │  corpus.chunking         │  512 chars / 80 overlap
                         │  (_chunk_single_doc)     │  contract:
                         └─────┬──────────────┬─────┘  tests/test_chunking_contract.py
                               │              │
                               ▼              ▼
                        ┌────────────┐  ┌────────────┐
                        │chunks.json │  │images.json │  image ↔ host chunk
                        │(408 chunks)│  │            │  (logged only — §3)
                        └─────┬──────┘  └────────────┘
                              │
            ┌─────────────────┼──────────────────────────┐
            │ bge-m3 dense    │ rank_bm25                │ rag.insert(texts,
            ▼ (1024-d)        ▼                          ▼   ids=chunk_ids)
   ┌──────────────────┐ ┌──────────────────┐  ╔═══════════════════════════════╗
   │ storage/         │ │ storage/         │  ║ LightRAG graph build          ║
   │ vector_store.json│ │ bm25_store/      │  ║ lightrag-hku==1.5.4           ║
   │ (+ corpus hash)  │ │ (+ corpus hash)  │  ║ extraction: qwen/qwen3.8-27b  ║
   └──────────────────┘ └──────────────────┘  ║ → lightrag_data/ (graphml,    ║
                                              ║   KV stores, entity/relation/ ║
                                              ║   chunk vector DBs)           ║
                                              ╚═══════════════════════════════╝
```

- **One graph, two consumers.** `lightrag_data/` is written only by the pinned
  `lightrag-hku` baseline. `lightrag_ce` queries it natively;
  `lightrag_hybrid_v2` reads the same persisted artifacts **read-only** via
  `index/lightrag_graph_store.py` (no `lightrag-hku` import).
- **Graph-extraction model.** The persisted Iteration 2 graph was built with
  `qwen/qwen3.8-27b`. Use the frozen graph to reproduce the exact retrieval
  inputs; rebuilding with the same model does not guarantee the same graph.
- Storage is local JSON + a persisted LlamaIndex-style vector store. No
  Postgres (pgvector is iter-4).
- **Hybrid parsing backend:** `opendataloader-pdf-hybrid --port 5002
  --enrich-picture-description --enrich-formula` routes complex pages to
  Docling (tables, formula LaTeX, picture descriptions).

## 2. Query-time flow (per question, all four methods back-to-back)

`evaluation/run_eval.py` iterates **question-major**: for each of the 100
questions it runs all four methods in turn to reduce the effect of server-side
latency drift. This does not guarantee identical conditions.

```
                    query (1 of 100 Qs)
                          │
   ┌──────────────────────┴──────────────────────────────────────────────┐
   │ naive_ce            vector top-28 ──────────────► CE → top-10       │
   │                                                                     │
   │ hybrid_ce           vector top-28 ┐                                 │
   │                     BM25   top-28 ┴► RRF (on chunk_id) → 28 ► CE →  │
   │                                                          top-10     │
   │                                                                     │
   │ lightrag_hybrid_v2  vector top-6 ┐                                  │
   │ (ours, 0 LLM calls) BM25   top-6 ┴► RRF (on chunk_id) → 10 seeds    │
   │                       → seed chunks → linked graph entities         │
   │                       → rank by cosine(query, entity) → ≤14 anchors │
   │                       → one hop:                                    │
   │                           · ≤2 neighbours / anchor (ranked by       │
   │                             relation + entity cosine), ≤2 chunks    │
   │                             each (chunk cosine)                     │
   │                           · all chunks of relations incident to     │
   │                             the anchors                             │
   │                       → seeds ∪ expansion → cosine pre-rank → ≤28   │
   │                       → CE → top-10                                 │
   │                       + graph text: entities of the 10 chunks and   │
   │                         relations among them, relevance-ordered,    │
   │                         token-budgeted (6000 ent / 8000 rel)        │
   │                                                                     │
   │ lightrag_ce         gpt-oss-20b keyword call (hl/ll keywords)       │
   │ (native baseline)   → QueryParam(mode="mix", only_need_context=True,│
   │                       chunk_top_k=10), same CE via                  │
   │                       rerank_model_func → top-10 chunks             │
   │                       + its retrieved entities/relations, same      │
   │                         token budget (6000 ent / 8000 rel)          │
   └──────────────────────────────────┬──────────────────────────────────┘
                                      │ context (≤10 chunks [+ graph text])
                                      ▼
                       ┌──────────────────────────────┐
                       │ shared Groq answer prompt    │  openai/gpt-oss-20b
                       │ (context + query)            │  (same for every method)
                       └──────────────┬───────────────┘
                                      │  empty answer? → capacity fallback:
                                      │  same model/prompt, larger budget
                                      ▼
                                   answer
                                      │
                                      ▼
                       ┌──────────────────────────────┐
                       │ TruLens judge (Groq via      │  openai/gpt-oss-120b
                       │ LiteLLM), 0–1 scale          │
                       │  · groundedness              │  RAG triad only
                       │  · answer_relevance          │  (no golden-answer
                       │  · context_relevance         │   metric — §2.3)
                       └──────────────┬───────────────┘
                                      ▼
                  results_{method}.json (scores + efficiency + timing)
                                      │
                                      ▼
                       ┌──────────────────────────────┐
                       │ aggregate → comparison.json  │  per-category mean +
                       │                              │  overall mean
                       └──────────────────────────────┘
```

CE = cross-encoder `BAAI/bge-reranker-v2-m3`. Pool size 28 = `lh_pool_cap`;
final 10 = `lh_topn` (native: `lightrag_chunk_top_k`). Native LightRAG keeps
its own (larger) pre-rerank pool.

### 2.1 What every cell records

- **Answer + context** fed to the judge, `retrieved_chunk_ids`.
- **Efficiency:** retrieval-side LLM calls / prompt + completion tokens (0 for
  our three methods; native reports its keyword call), pre-CE candidate pool.
- **Latency decomposition:** retrieval / cross-encoder / answer ms, plus answer
  token usage (prompt / completion / reasoning).
- **Answer fallback** metadata (whether the capacity retry fired / resolved).
- **Provenance:** `corpus_hash` + `dataset_hash` + config snapshot.

### 2.2 Categories (100 Qs)

| category | n |
|---|--:|
| cross_document | 40 |
| multi_hop | 20 |
| same_document | 20 |
| lookup | 10 |
| paraphrase | 10 |

### 2.3 Judge scope

The reported run scores **only the TruLens RAG triad**. The custom
`ground_truth_agreement` feedback (answer vs golden answer) exists in
`evaluation/judge.py` but is not part of the TruLens triad, so the run's
patch removed it from judging and from the per-cell mean (3 metrics, not 4).
The archived `results_*.json` contain no ground-truth scores. Golden answers
remain in `dataset.json` for future reference-based evaluation. Retrieval
metrics (Recall@k / nDCG / MRR) are deferred to iter-3.

## 3. Images (logged, not used)

After the answer is generated, `run_eval` looks up images whose host chunk is
among the retrieved chunks (`attach_images`, max 3) and records their ids as
`attached_image_ids` in the results file and `runs/runs_sidecar.jsonl`.
These ids **do not reach the answer prompt, the judge, or the aggregate** —
the context string is built before this step and the judge sees only
context / answer / question. Images are not returned as a
user-facing output in iter-2; images as a real feature are iter-3.

## 4. Design invariants

- **Shared synthesis.** Same answer prompt, answer model,
  cross-encoder and final chunk budget across all four methods.
  `lightrag_ce` uses `only_need_context=True` so its context is answered by
  the shared prompt, not LightRAG's own synthesizer.
- **Same graph, different retrieval policy.** v2 and native LightRAG read the
  same `lightrag_data/` graph. v2 replaces LightRAG's query-time keyword LLM
  call with BM25+vector RRF seeds and a bounded one-hop expansion; the
  comparison is still system-vs-system (pool construction and graph-text
  assembly also differ), not a pure isolation of the keyword call.
- **`hybrid_ce` is a system control, not an expansion-off ablation.** Both
  hand the cross-encoder a pool of ≤28 and keep 10, but the pools are built
  differently: `hybrid_ce` fills it with **28 RRF chunks** from deeper
  BM25/vector retrieval (top-28 each), while v2 starts from **10 RRF seeds**
  (top-6 each) and fills the rest with graph neighbours. v2 also adds graph
  descriptions; `hybrid_ce` is chunks-only. `lightrag_hybrid_v2 − hybrid_ce`
  therefore compares "graph expansion + graph text" against "wider hybrid
  retrieval" at equal pool and final caps — it does **not** isolate
  expansion's individual effect (see [the report](system_report.md), §8.2).
- **Fusion keys on `chunk_id`.** `index/fusion.py:RRFRetriever` merges the
  same chunk across vector and BM25 (LlamaIndex's stock fusion keyed on a
  content+metadata hash and failed to merge them).
- **Incremental at the chunk layer** (AGENTS.md §13): unchanged `doc_id`s are
  not re-chunked/re-embedded; vector and BM25 stores rebuild only when the
  corpus hash changes. LightRAG dedups re-inserted chunk ids.

## 5. Runtime artifact paths

These paths describe the layout expected by the runner. See the [experiment
README](README.md#local-evidence-and-restore) for the archived local copy.

```
stem_rag_lab_assistant/
├── dataset/*.pdf                             ← source PDFs (15)
├── dataset/questions_dataset/dataset.json    ← 100 Qs (v2) + golden answers + category + source_chunk_ids
├── loaded_data/                              ← OpenDataLoader JSON per PDF
├── chunks.json                               ← chunk_id, doc_id, text, embedding, metadata
├── images.json                               ← image_id, doc_id, page, bbox, src, caption, ai_description, linked_chunk_id
├── storage/vector_store.json                 ← bge-m3 vectors (+ vector_store.corpus_hash.txt)
├── storage/bm25_store/                       ← BM25 index (+ corpus hash)
├── lightrag_data/                            ← LightRAG working_dir: shared graph for lightrag_ce + lightrag_hybrid_v2
├── src/stem_rag_lab_assistant/evaluation/results_{method}.json ← per-method judged results
├── src/stem_rag_lab_assistant/evaluation/comparison.json       ← aggregated scores
├── runs/runs_sidecar.jsonl                   ← (question, method) → retrieved chunks + attached_image_ids
└── runs/<run_id>/                            ← frozen run: manifest, results, judge feedback, API usage
```

`graph.json` (our own extraction) and the `hybrid_graph` / v1
`lightrag_hybrid` / no-CE `naive` / `hybrid` code paths remain in the repo but
are not part of the iter-2 evaluated set.

## 6. Post-experiment fix: LightRAG model routing

For new inserts, the native adapter uses LightRAG's `extract` role with
`EXTRACTION_LLM_MODEL` (default `qwen/qwen3.8-27b`). Query-time keyword
extraction still uses `LIGHTRAG_LLM_MODEL` (default `openai/gpt-oss-20b`).
Previously the adapter used the keyword model for both. Changing the model
does not rebuild an existing graph or re-extract its processed documents.

**No impact on the reported Iteration 2 results.** The [archived launcher](provenance/run_eval.py)
explicitly bypassed native startup insertion, so the incorrect insert-time
binding was never used during that run. The native baseline and v2 both read
the prebuilt graph. The [manifest](provenance/manifest.json.txt) records this
and the graph/index hashes. Offline verification matched all 12 protected
LightRAG storage files to the pre-run archive and manifest, and all four raw
result files to their original hashes. No experiment was rerun.
