# Graph-Augmented Hybrid RAG for Educational Engineering Content

*Iteration 2 — 15 documents, 100 questions, four retrieval methods with a shared maximum chunk budget.*

## Abstract

We compare four retrieval strategies for Retrieval-Augmented Generation (RAG)
over **15 related Electrical and Computer Engineering (ECE) PDFs (408 chunks)**:
dense vector retrieval (**naive_ce**), hybrid BM25+vector fusion
(**hybrid_ce**), a pinned native **LightRAG** retrieval baseline (**lightrag_ce**), and
our contribution **LightRAG-Hybrid** (**lightrag_hybrid_v2**), which drives one-hop
expansion over LightRAG's own knowledge graph with *lexical* (BM25+vector) seeds
and **no per-query keyword LLM**. All four methods share the same embedding model,
answer model, answer prompt, cross-encoder and **maximum final chunk budget
(10 chunks)**. The graph methods additionally supply entity/relation descriptions,
so total context tokens are not equalized. We evaluate on **100 questions** with
the **TruLens RAG triad**
(`groundedness`, `answer_relevance`, `context_relevance`) scored 0–1 by
`gpt-oss-120b`.

All results come from **one question-interleaved four-method evaluation**.
**LightRAG-Hybrid and the configured native baseline achieve similar
observed mean triad scores** (**0.864 vs 0.862**; naive_ce 0.851, hybrid_ce 0.843).
Their paired mean difference is approximately +0.0020 (Wilcoxon unadjusted
p=0.51); no overall pairwise comparison survives correction across all six comparisons. This does
not establish equivalence. Both graph methods have higher observed groundedness
than the nongraph controls, and v2 has the highest observed cross-document mean;
the run does not support a multi-hop advantage. The contribution's observed
advantage is **retrieval efficiency**: it uses **zero retrieval-side LLM calls**
(vs one keyword-extraction call / 889
tokens per query), a **3.58× smaller pre-rerank candidate pool** (mean 23.03 vs 82.43),
and **2.44× lower recorded initial-attempt method latency** (3.29 s vs 8.06 s),
close to the nongraph controls (3.35 / 3.28 s). A uniform capacity fallback
resolved every empty answer (20 cells, 0 unresolved); reported scores use the
final answers, while recorded latency excludes additional synthesis attempts.
These findings are preliminary and specific to this benchmark and configuration.

---

## 1. Introduction

RAG systems combine information retrieval with large language model (LLM)
synthesis to ground answers in source documents. Educational content is a
demanding setting: questions frequently require **cross-document synthesis**,
**multi-hop prerequisite chains**, and concept linking, where pure similarity
search may miss required context. Graph-augmented systems such as LightRAG build
a knowledge graph over the corpus and retrieve through it.

This iteration asks **what retrieval efficiency a graph-based policy can
achieve alongside similar observed triad scores**. The comparison shares
embeddings, answer model and prompt, cross-encoder, and a maximum final chunk
budget of 10. Our three methods share a pre-rerank candidate cap of 28; native
LightRAG retains its own larger pool. Graph descriptions are supplied by the
two graph methods, so the comparison does not equalize total context tokens.

- The **native LightRAG baseline uses our cross-encoder** and a final
  `chunk_top_k=10`, retaining its default entity/relation search depth
  (`top_k=40`) and related-chunk setting (`related_chunk_number=5`). Its
  retrieved evidence is passed to the shared answer synthesis.
- The contribution uses **BM25+vector seeds and no query-side LLM**. It also
  bounds the candidate pool and constructs graph text differently. The
  experiment compares these complete retrieval configurations; it does not
  isolate the keyword call's contribution to the latency difference.

### 1.1 Contributions

- A **system-vs-system** comparison of four retrieval strategies (dense,
  hybrid, native LightRAG, LightRAG-Hybrid) sharing models, answer prompt,
  cross-encoder and a maximum final chunk budget.
- **LightRAG-Hybrid v2**: hybrid RRF seeds → seed-chunk→entity lookup →
  cosine-ranked anchors and one-hop entity **and** relation expansion over
  LightRAG's own persisted graph (read-only, no `lightrag-hku` runtime dependency)
  → cosine pool cap → full candidate-pool cross-encoder → up to 10 chunks with
  relevance-ordered graph descriptions, **with zero retrieval-side LLM calls**.
- A **figure-aware side channel**: parsed images are deterministically linked to
  their host chunks and attached to results as references for every method
  (not fed to the text model; not scored — see §5).
- An **efficiency-focused evaluation**: per-cell latency decomposition
  (retrieval / cross-encoder / answer), pre-rerank candidate-pool size,
  retrieval-side LLM calls and tokens, and a uniform capacity fallback.

---

## 2. System Architecture

### 2.1 Overview

```mermaid
graph TD
    subgraph Corpus Layer
        PDF["15 ECE PDFs<br/>(lectures + labs)"]
        ODL["OpenDataLoader<br/>(Hybrid mode)"]
        Chunk["Page-aware chunking<br/>(512-char target, 80 overlap)"]
        IMG["images.json<br/>(224 figures)"]
    end
    subgraph Index Layer
        VEC["Vector Index<br/>(bge-m3, 1024-d)"]
        BM25["BM25 Index<br/>(lexical)"]
        LGRAPH["LightRAG Graph<br/>(2048 entities, 2811 relations)"]
        RERANK["Cross-Encoder<br/>(bge-reranker-v2-m3)"]
    end
    subgraph Methods
        NAIVE["naive_ce<br/>vector top-28 → CE → 10"]
        HYB["hybrid_ce<br/>RRF top-28 → CE → 10"]
        LH["lightrag_hybrid_v2<br/>RRF seeds → cosine-ranked graph expansion<br/>pool ≤28 → CE → 10"]
        LR["lightrag_ce<br/>native LightRAG + CE → 10"]
    end
    subgraph Synthesis
        PROMPT["Shared answer prompt"]
        LLM["gpt-oss-20b"]
    end
    subgraph Evaluation
        JUDGE["TruLens RAG triad<br/>(gpt-oss-120b)"]
    end
    PDF --> ODL --> Chunk
    ODL --> IMG
    Chunk --> VEC & BM25 & LGRAPH
    VEC --> NAIVE & HYB & LH
    BM25 --> HYB & LH
    LGRAPH --> LH & LR
    RERANK --> NAIVE & HYB & LH & LR
    NAIVE & HYB & LH & LR --> PROMPT --> LLM --> JUDGE
    IMG -. "attach by linked_chunk_id" .-> PROMPT
    style LH fill:#2d5016,stroke:#4a7c28,color:#fff
```

### 2.2 Query-time flow

All four methods end with **the same maximum budget of 10 chunks** and feed the
**same** Groq answer prompt. `lightrag_hybrid_v2` and `lightrag_ce` additionally
prepend token-budgeted entity/relation descriptions (graph text); `naive_ce` and
`hybrid_ce` are chunks-only. Shared chunk limits and graph-text ceilings do not
imply equal total context tokens or equal amounts of source evidence.

---

## 3. Corpus & Preprocessing

### 3.1 Source documents

15 PDFs from two related ECE courses → **408 chunks**
(`corpus_hash sha256:15f8c45f…`).

| document | chunks | | document | chunks |
|---|--:|---|---|--:|
| chapter2_dc_ac_meter | 62 | | chapter 5 ADC and DAC | 54 |
| Measurement_Science_Sensors | 39 | | chap 3 DC&AC BRIDGES | 37 |
| Measurement_Science_measurements_Instruments_II | 35 | | chapter_7_function_generators… | 35 |
| Measurement_Science_sensors_readout… | 34 | | l8 | 25 |
| chapter-1 Error in measurement | 25 | | Lecture11 | 28 |
| Lab1 | 12 | | chapter(4) oscilloscope | 11 |
| Lab4 | 5 | | Lab3 | 4 |
| Lab2 | 2 | | **total** | **408** |

### 3.2 Document parsing (OpenDataLoader hybrid)

PDFs are parsed by **OpenDataLoader in hybrid mode**, which routes complex pages
(tables, formulas, figures) to a Docling AI backend while simple text pages stay
on the fast Java path.

Backend (started separately):

```bash
opendataloader-pdf-hybrid --port 5002 --enrich-picture-description --enrich-formula
```

Client call (`corpus/load.py`):

```python
opendataloader_pdf.convert(
    input_path=pdfs, output_dir="loaded_data/", format="json",
    image_output="external", hybrid="docling-fast", hybrid_mode="full",
    hybrid_url="http://localhost:5002",
)
```

Two incremental modes are supported: `--only-missing` (skip PDFs whose output
JSON exists and whose source hash is unchanged) and `--only <doc_id>` (parse one
document per `convert()` call, isolating heavy docs). On this corpus five heavy
documents were parsed with `--enrich-formula` **only** (the 6 GB GPU OOM'd with
`--enrich-picture-description`); their `ai_description` is therefore empty. This
has **no effect on retrieval or scoring** — descriptions are not part of chunk
text and images are not scored (§5).

### 3.3 Chunking

We use **page-aware chunking** to preserve the organization of slide-based
course material and maintain page-level provenance. Chunks are assembled by
walking the OpenDataLoader element tree in order, with page boundaries kept
separate. Within a page, a **512-character grouping target** subdivides denser
text between parsed elements. Individual paragraphs, lists, formulas and
tables remain intact, so this is a soft target rather than a hard length limit.
An **80-character overlap** carries preceding text into the next chunk at
within-page size splits; it is not applied across page boundaries.

The observed corpus supports this slide-oriented choice:

| Material | Pages with extracted text | Text ≤512 characters | Pages retained as one chunk |
|----------|:---:|:---:|:---:|
| Lecture PDFs | 359 | 330 (92%) | 337 (94%) |
| Lab PDFs | 11 | 3 (27%) | 3 (27%) |

Most lecture pages therefore remain single chunks, while denser lab pages are
usually divided into multiple chunks. Preserving longer parsed elements
explains why some pages remain intact despite exceeding the target. Across the
408 chunks, the median length is **280.5 characters**; **10 chunks exceed 512
characters**, with a maximum of **1187**. Page boundaries provide a structural
unit, but do not guarantee that every chunk is semantically self-contained.

This configuration is held fixed across methods to compare retrieval systems
under common preprocessing constraints. The study evaluates retrieval under
one shared evidence representation rather than optimizing chunk size for each
method. The exact value 512 is a practical corpus-oriented choice, not a
benchmark-optimized or universally optimal size; the findings are conditional
on this chunking policy.

Each chunk records:
`chunk_id` (`{doc_id}::ch_{order:05d}`), `page_number`, `doc_n_pages`,
`element_type`, `chunk_order_index`, `file_path`, `bbox`, and the reverse index
`linked_image_ids`.

### 3.4 Incremental ingest & provenance hashing

The pipeline supports incremental corpus growth. `corpus/ingest.py` is
dict-keyed by `doc_id` and skips documents whose content hash is unchanged
(only new/changed docs are re-chunked and re-embedded); removed docs are pruned.
A canonical `sha256:` provenance scheme (`hashing.py`) drives freshness:
`corpus_hash` over sorted `(chunk_id, sha256(text))` and `dataset_hash` over
sorted question content. The corpus hash gates both the BM25 and vector stores'
freshness (rebuild when stale) and is stamped into `chunks.json`,
`dataset.json`, and every `results_*.json`.

---

## 4. Retrieval Methods

All four methods share: **embedding** `BAAI/bge-m3` (1024-d), **answer model**
`openai/gpt-oss-20b`, **answer prompt** (base answers strictly on the provided
context, cite `[chunk_id]`, preserve technical notation, state when context is
insufficient), **cross-encoder** `BAAI/bge-reranker-v2-m3`, and **maximum final
budget of 10 chunks**. Every method's result is scored by the same judge.

### 4.1 naive_ce — dense + cross-encoder

Pipeline: query → bge-m3 embedding → **vector top-28** candidates → cross-encoder
→ **top-10** → chunks-only context → answer.

This dense control retrieves a wide candidate set and lets the cross-encoder
choose up to 10 chunks. No retrieval-side
LLM. Configuration: `vector candidate depth = 28` (= `lh_pool_cap`), `top_n = 10`.

### 4.2 hybrid_ce — BM25 + vector RRF + cross-encoder

Pipeline: query → [vector top-28 ∪ BM25 top-28] → **Reciprocal Rank Fusion** →
top-28 fused candidates → cross-encoder → **top-10** → answer.

RRF merges the two ranked lists without score normalization:

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k_{\text{rrf}} + \text{rank}_r(d)}, \quad k_{\text{rrf}} = 60.$$

A **critical implementation note**: LlamaIndex's stock fusion keys on a
content+metadata hash, and because our vector and BM25 nodes carry slightly
different metadata the same chunk hashed differently across retrievers — so
duplicates were not merged and the pooled candidate list shrank below the
requested size after a post-hoc de-duplication. We replaced it with an
**id-keyed RRF** (`index/fusion.py`, keyed on `chunk_id`) so cross-retriever
agreement is rewarded and the candidate budget is realized exactly. No retrieval
LLM. Configuration: the vector and BM25 sub-retrievers each return 28 candidates,
fused to 28 (the shared candidate budget), then the cross-encoder keeps
`top_n = 10`.

### 4.3 lightrag_hybrid_v2 — lexical graph retrieval (contribution)

Pipeline:

```text
Vector top-6 + BM25 top-6
      → id-keyed RRF → up to 10 unique seed chunks
      → seed-chunk → entity lookup
      → query/entity cosine ranking → up to 14 anchors
             ├─ Neighbour branch, per anchor:
             │    query/edge cosine → up to 2 neighbour entities
             │    query/chunk cosine → up to 2 source chunks per neighbour
             └─ Relation branch:
                  source chunks of ALL relations incident to these anchors
      → union with seeds + de-duplication
      → if pool >28: query/chunk cosine → top-28
      → full-pool cross-encoder → up to 10 chunks
      → source lookup from final chunks → entities + relations among them
      → cosine-ranked, budgeted graph descriptions + final chunks → answer
```

The graph is **LightRAG's own extracted graph**, read read-only from the
persisted `lightrag_data/` artifacts via NetworkX/JSON. V2 also reads the
persisted entity and relation embeddings from `vdb_entities.json` and
`vdb_relationships.json`. The contribution path has **no `lightrag-hku` runtime
dependency** and never mutates these artifacts. One query embedding is reused
for dense seed retrieval and subsequent cosine rankings; chunk scores are
cached within the query. Graph-vector dimensions, finite nonzero norms and
coverage of the graph's entity/edge identifiers are validated before use.

**Anchor selection.** Only entities linked to the RRF seed chunks are eligible.
They are ordered first by query/entity cosine, then by the sum of RRF scores
of supporting seed chunks, then by stable entity identifier. The first
**14 anchors** drive expansion. RRF determines the seed chunks; its support
score is a secondary tie-breaker for anchors. This is a source lookup followed
by relevance ranking within the eligible set, rather than a global entity search.

**Two complementary expansion branches.** For each anchor, incident edges are
ordered by query/relation cosine, then neighbour-entity cosine and stable
identifier. Up to **two neighbour entities** are selected, and up to **two
source chunks per neighbour** are selected by query/chunk cosine, with chunk
identifier breaking ties. Separately, all relation-source chunks touching the
selected anchors are collected from `kv_store_relation_chunks.json`. This
second branch is not restricted to the two chosen neighbours: relation-source
evidence and the neighbour entities' source chunks are different mappings.
Relations are identified by anchor adjacency/source mappings; their embeddings
rank eligible edges rather than performing a global relation-vector search.

The seed, neighbour-source and relation-source chunks are unioned and
deduplicated. Overlapping neighbour selections consume their selection slots;
there is no backfill to force a larger pool. If the union exceeds **28 chunks**,
query/chunk cosine selects the top 28, with chunk identifiers breaking ties.
Smaller pools retain every candidate in stable identifier order. The
cross-encoder scores the **whole retained pool** and keeps up to 10 chunks.
Seeds have no reserved slots and can be removed by either the cosine pool cap
or the cross-encoder.

**Graph text follows the final evidence.** Eligible descriptions belong to
entities linked to the CE-selected chunks and relations whose two endpoints
are in that entity set. Entity descriptions are ordered by query/entity cosine,
then the number of returned chunks supporting them and stable identifier;
relation descriptions are ordered by query/relation cosine and endpoint
identifiers. Whole descriptions that do not fit their remaining budget are
skipped, allowing later descriptions to fit without truncating individual
records.

**Zero retrieval-side LLM calls:** the query is never decomposed into keywords;
seeds come directly from BM25+vector RRF. This removes the native baseline's
keyword-extraction call; the bounded candidate pool is a separate source of
retrieval efficiency.

Configuration: `seed_k = 10`, `seed_entity_cap = 14`, `neighbour_cap = 2`,
two source chunks per neighbour, `pool_cap = 28`, `top_n = 10`.

**Graph-text budgets.** The `6000 / 8000 / 14000` ceilings apply to entity
descriptions, relation descriptions and their combined budget, respectively.
The first two mirror native LightRAG's entity/relation defaults; the combined
ceiling is their sum and does not further constrain these defaults. The shared
adapter estimates tokens as `max(1, len(text) // 4)`, so these are approximate
budgets rather than exact tokenizer limits. They are separate from anchor,
candidate and final-chunk caps and do not include the appended chunk texts.
Both graph methods use these adapter ceilings, but their description selection
and packing policies differ, so equal ceilings do not imply equal prompt sizes.

**Why 14 anchors.** With two neighbours and two source chunks per neighbour,
`14 × 2 × 2 = 56` permits up to twice the 28-candidate budget in supplementary
neighbour selections before deduplication and final pool capping. This is a
resource-based exploration allowance, not a claimed optimal entity count.
It is not an upper bound on the raw union: seeds and the separate incident-
relation branch also contribute candidates. The caps are fixed for this study;
no benchmark-score hyperparameter sweep is used to select them.

**Why the candidate pool is 28.** This is an **a priori** resource bound, not a
value tuned on the benchmark: it is **≈2.5–3× the final context budget**
(`top_n = 10`), giving the cross-encoder ample headroom to re-order while its
cost stays bounded (mean 1.15 s at 23.03 candidates on the 6 GB GPU). The cap is
fixed across our three methods and every question; v2's realized pool can be smaller.
Native LightRAG retains its own merged pool (observed mean ≈ 82). The pinned
native pipeline exposes no direct merged-pool cap before reranking, although
its search depths and related-chunk settings affect the pool indirectly.
This comparison measures the selected configurations, rather than establishing
that this pool size is necessary for native LightRAG or optimal for either method.

### 4.4 lightrag_ce — native LightRAG with shared cross-encoder

The native library (`lightrag-hku==1.5.4`) is a pinned, throwaway black-box
baseline. It builds its own graph and indexes over our exact chunk texts and
ids, then queries in `mix` mode (graph + vector + keyword) with
`only_need_context=True`.

The adapter shares two controls with the contribution:

- **Same cross-encoder** — our `CrossEncoderReranker` is wired in as LightRAG's
  `rerank_model_func`, and its internal `-chunk-NNN` ids are normalized back to
  our `chunk_id`s (so gold-overlap and image attachment work).
- **Shared maximum chunk budget** — `chunk_top_k = 10`. Both graph methods
  also apply the same graph-text ceilings, but select different descriptions
  and supply different total token counts.

Its **query-side keyword extraction** runs on `openai/gpt-oss-20b` (a dedicated
`lightrag_llm_model` binding; our own graph-extraction model is separate). This
is the one **retrieval-side LLM call per query** in the comparison (mean 889
tokens/query). Native retrieval merges vector, entity and relation chunk
candidates using its default retrieval depths; this produces the larger
pre-rerank pool observed in §7.

### 4.5 Cross-encoder reranking

Every method ranks candidates with `BAAI/bge-reranker-v2-m3`, a cross-encoder
that processes the `(query, chunk)` pair jointly. Batched forward passes keep it
within a 6 GB GPU. The candidate pool handed to the cross-encoder differs by
design (up to 28 for our methods; native LightRAG's own ~82-chunk merge), with
**up to 10 final chunks for every method**. Candidate counts measure reranking
workload, separately from keyword-extraction token usage.

---

## 5. Images (side channel)

Images are parsed into a **separate artifact**, `images.json`
(`{version, images: [...]}`) with fields
`image_id, doc_id, page, bbox, source_path, caption_text, ai_description,
linked_chunk_id, format`. On this corpus: **224 images, 222 linked** to a host
chunk, 84 carrying an AI description, **0 real captions**.

Linkage is **deterministic**, not similarity-based: OpenDataLoader assigns each
image a positional id and (when present) a `linked content id` for its caption;
chunking records the image on its positional host chunk via `linked_image_ids`,
and `images.json` cross-references back to that `linked_chunk_id`.

**At query time (identical for every method):** the retrieved chunks are looked
up in `images.json`, and up to the **top-3 images whose host chunk ranked
highest** are returned alongside the answer as **references**
(`source_path`, `caption_text`, `ai_description`).

This iteration **does not merge image descriptions into chunk text** and does
**not** score images: the answer model is text-only and images are a UI
reference payload. Image retrieval is therefore not evaluated here; it is a
carried-forward feature (iteration 3). Per-method attachment counts are reported
in §7.4 only to confirm the attachment path runs for all four methods.

---

## 6. Evaluation Setup

### 6.1 Dataset

**100 questions** (`dataset.json`), authored and reviewed against a protocol
document, with a golden answer and source-chunk ids per question. Category
distribution follows the project protocol:

| Category | Count | Description |
|----------|:---:|-------------|
| Cross-document synthesis | 40 | Requires information from ≥2 documents |
| Multi-hop / prerequisite | 20 | Requires chained reasoning |
| Same-document conceptual | 20 | Within one document |
| Exact-term / formula lookup | 10 | Precise formula or definition |
| Paraphrase / terminology mismatch | 10 | Different vocabulary than the source |

`dataset_hash = sha256:694b09a9…`; all source-chunk ids reference existing
chunks.

### 6.2 Metrics — the TruLens RAG triad

Each `(question, method)` cell is scored 0–1 by `gpt-oss-120b` via **TruLens**
(LiteLLM provider). We report the standard **RAG triad**:

| Metric | TruLens feedback | What it measures |
|--------|------------------|------------------|
| **Groundedness** | `groundedness_measure_with_cot_reasons` | Fraction of answer claims supported by the retrieved context |
| **Answer relevance** | `relevance_with_cot_reasons` | How directly the answer addresses the question |
| **Context relevance** | `context_relevance_with_cot_reasons` | How relevant the retrieved context is to the question |

The **headline number is the mean of these three standard TruLens feedbacks**.
The custom golden-answer agreement feedback is outside this selected framework
and is omitted from this evaluation, which runs only the three triad feedbacks.
Context relevance evaluates the retrieved context; groundedness and answer
relevance also depend on the generated answer. The triad is therefore a
system-level evaluation, not an
isolated retrieval measure or a claim of overall factual correctness. Golden
answers do not enter the three triad feedback calls.

### 6.3 Capacity fallback

`gpt-oss-20b` reasons by default and occasionally exhausts its completion budget
on reasoning, returning **empty** content. Because swapping models would break
the same-answer-model fairness lock, a uniform **capacity** fallback retries the
**same model** with the **same prompt and reasoning**, at a higher
`max_completion_tokens = 8192`, for up to 4 fresh samples. It is applied
identically to every method and flagged per record. On this run it rescued every
empty cell (naive_ce 4, hybrid_ce 4, lightrag_hybrid_v2 4, lightrag_ce 8;
**0 unresolved**).

### 6.4 Efficiency instrumentation

Every answer function reports a latency decomposition — local **retrieval**,
**cross-encoder**, and **answer** (remote) — plus the answer call's
prompt/completion/reasoning tokens; the pre-rerank **candidate-pool size**; and
retrieval-side **LLM calls/tokens**. This makes the cost claims auditable
per cell. All 400 results come from the **same evaluation on 2026-10-13**,
recorded in `runs/four_method_triad_rerun_20261013T142603Z/`. The run is
**interleaved by question**, in the order naive_ce → hybrid_ce → v2 → native
LightRAG, reducing their separation in time without eliminating server-side
latency drift or order effects. The corpus and graph/index artifacts are frozen;
native startup ingestion is bypassed and keyword-response caching is disabled,
so each native result includes a real keyword-extraction call.

**Reproducibility convention:** compare methods evaluated together under the
same frozen settings. Mixing results from separate runs is a less reliable
basis for comparison: generated answers, LLM-judge feedback and remote latency
can vary even with pinned dependencies and unchanged retrieved evidence.
Interleaving improves comparability without guaranteeing identical repeat scores.

All latency averages in §7 exclude `Q001` (one-time model loading). A checkpoint
resume also introduced startup overhead at native Q080 and the other methods'
Q081. As a sensitivity check, excluding Q080/Q081 from every method as well
changes the native/v2 initial-attempt latency ratio from **2.44× to 2.42×**.
The main tables retain these cells under the existing Q001-only convention.

**Timing convention:** recorded method latency covers retrieval, reranking and
the initial synthesis attempt within the successful method invocation. It
excludes additional capacity-fallback samples and failed outer invocations or
their retry waits. Answer token usage likewise describes the initial synthesis
attempt; triad scores use the final answer after any capacity fallback. The
reported speed ratio uses this initial-attempt convention, not elapsed time to
obtain every final answer. Native retrieval time includes its keyword call and
internal cross-encoder; the latter is not timed separately.

---

## 7. Results

Scores are 0–1. Metric means are calculated from unrounded per-question scores
before display rounding. Averages exclude `Q001` for latency. All methods have
a **maximum final budget of 10 chunks** and return exactly 10 on every question.

### 7.1 Overall

| Method | Groundedness | Answer Rel. | Context Rel. | **Triad mean** |
|--------|:---:|:---:|:---:|:---:|
| naive_ce | 0.689 | 0.973 | 0.890 | **0.851** |
| hybrid_ce | 0.686 | 0.963 | 0.880 | **0.843** |
| **lightrag_hybrid_v2** | **0.725** | 0.973 | **0.893** | **0.864** |
| **lightrag_ce** | 0.722 | **0.977** | 0.887 | **0.862** |

The observed means span a 0.021 band. `lightrag_hybrid_v2 − lightrag_ce` is
approximately **+0.0020** (95% CI approximately [−0.017, +0.021], from a paired
percentile bootstrap with 20,000 resamples and random seed 42); the paired
test does not detect a difference. This interval permits differences in either
direction and does not establish equivalence.

The following exploratory comparisons use two-sided Wilcoxon signed-rank
tests over paired per-question triad means. Differences are rounded to 12
decimal places before ranking to preserve numerical ties. Holm adjustment is
applied across all six overall pairwise comparisons.

| Pair | Unadjusted p | Holm-adjusted p |
|------|:---:|:---:|
| naive_ce vs hybrid_ce | 0.229 | 0.687 |
| naive_ce vs lightrag_hybrid_v2 | 0.356 | 0.711 |
| naive_ce vs lightrag_ce | 0.142 | 0.570 |
| hybrid_ce vs lightrag_hybrid_v2 | 0.012 | 0.072 |
| hybrid_ce vs lightrag_ce | 0.047 | 0.236 |
| lightrag_hybrid_v2 vs lightrag_ce | 0.506 | 0.711 |

Both graph methods versus hybrid_ce cross the unadjusted 0.05 threshold, but
**no overall pairwise comparison survives correction**. The v2 − hybrid_ce
mean difference is +0.021; hybrid_ce − naive_ce is −0.008.

```mermaid
xychart-beta
    title "Triad mean by method (0-1)"
    x-axis ["naive_ce", "hybrid_ce", "lh_v2", "lightrag_ce"]
    y-axis "Triad mean" 0.80 --> 0.90
    bar [0.851, 0.843, 0.864, 0.862]
```

### 7.2 Per-category

| Category (n) | naive_ce | hybrid_ce | lightrag_hybrid_v2 | lightrag_ce |
|--------------|:---:|:---:|:---:|:---:|
| cross_document (40) | 0.811 | 0.796 | **0.831** | 0.823 |
| multi_hop (20) | **0.857** | 0.849 | 0.828 | 0.826 |
| same_document (20) | 0.871 | 0.869 | 0.881 | **0.894** |
| lookup (10) | 0.926 | 0.931 | **0.959** | 0.914 |
| paraphrase (10) | 0.884 | 0.877 | 0.937 | **0.973** |

V2 has the **highest observed cross-document mean** (+0.008 over native
LightRAG, +0.020 over naive_ce and +0.035 over hybrid_ce), and also leads the
lookup category. Native LightRAG has higher observed means in same_document
and paraphrase. **The results do not support a multi-hop improvement:** v2 and
native LightRAG score 0.828 / 0.826, below naive_ce / hybrid_ce at 0.857 / 0.849.

For the five exploratory v2-versus-native category comparisons, two-sided
Wilcoxon p-values are 0.451 / 0.615 / 0.717 / 0.188 / 0.188 in table order;
Holm-adjusted values are 1.000 / 1.000 / 1.000 / 0.938 / 0.938.
**None survives correction across these five categories.** With n=10–40 per
category, the observed leads do not establish category-specific superiority.

### 7.3 Retrieval efficiency and initial-attempt latency

| Method | pre-CE pool | retrieval LLM | retrieval tokens | retrieval ms | cross-enc. ms | answer ms | **initial-attempt method latency** |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| naive_ce | 28.00 | **0** | **0** | 342 | 1548 | 1464 | **3.35 s** |
| hybrid_ce | 28.00 | **0** | **0** | 321 | 1570 | 1385 | **3.28 s** |
| **lightrag_hybrid_v2** | **23.03** | **0** | **0** | 313 | 1151 | 1828 | **3.29 s** |
| lightrag_ce | **82.43** | **1** | **889** | 6056 | — | 2000 | **8.06 s** |

- **LightRAG-Hybrid achieves similar observed mean triad scores with
  zero retrieval-side LLM calls** — the configured native baseline makes one
  keyword-extraction call per query (mean 771 input + 118 output tokens), the
  contribution makes none.
- Its **pre-rerank candidate pool is 3.58× smaller** (mean 23.03 vs 82.43). V2's
  pool ranges from 13 to 28, with median 24; it reaches the cap on 39 questions.
  Native LightRAG merges its vector + entity + relation chunks into one pool and
  exposes no direct merged-pool cap before reranking. The pool is governed
  indirectly by `top_k=40` and `related_chunk_number=5`; observed mean 82.43
  (median 83, p90 103, range 46–122). The contribution caps at 28 by design and
  therefore scores fewer candidate pairs. Native cross-encoder time is included
  in its retrieval time, so a separate reranking speed ratio is not measured.
- **Initial-attempt method latency: 3.29 s vs 8.06 s (2.44× lower)** under
  the convention in §6.4. V2 is also close to the nongraph controls
  (3.35 / 3.28 s), though this comparison does not isolate graph-expansion
  overhead. Native retrieval averages 6.06 s, including keyword extraction and
  internal reranking. Removing the keyword call and bounding reranking workload
  are distinct efficiency changes; this run does not separate their effects.

Total answer context is not token-matched. Recorded initial answer prompt
tokens average **1397 / 1391 / 7964 / 9673** for naive_ce / hybrid_ce / v2 /
lightrag_ce, respectively (excluding Q001). The smaller candidate pool reduces
cross-encoder workload; it does not directly reduce the preceding keyword
LLM's prompt cost. V2's initial answer prompt is **17.7% smaller than native's**,
but substantially larger than those of the chunks-only controls. Avoiding the
keyword call and supplying a smaller answer prompt support an LLM-cost advantage
relative to this native configuration; the candidate-pool ratio measures CE
workload rather than proportional LLM-token savings. Token counts and latency
describe the selected configurations, not a complete monetary-cost or
graph-construction comparison.

Recorded `total_latency` (initial-attempt method latency plus the three triad
evaluations) is 12.25 / 12.27 / 14.26 / 19.56 s for naive_ce / hybrid_ce /
lightrag_hybrid_v2 / lightrag_ce. It also excludes the additional attempts
described in §6.4. Feedback definitions are shared, but judging time varies
with context and answer content; it is not part of the method speed comparison.

### 7.4 Fallback & image attachment

| Method | fallback used | unresolved | cells with ≥1 image | image refs |
|--------|:---:|:---:|:---:|:---:|
| naive_ce | 4 | 0 | 93 | 257 |
| hybrid_ce | 4 | 0 | 92 | 255 |
| lightrag_hybrid_v2 | 4 | 0 | 95 | 260 |
| lightrag_ce | 8 | 0 | 93 | 252 |

All 20 empty answers were rescued; no method lost a cell. The image side channel
runs for all four methods (the iter-1 native-LightRAG id bug that zeroed its
attachments is fixed). Images are not scored.

---

## 8. Analysis

### 8.1 Similar observed triad scores, different retrieval efficiency

On this corpus and benchmark, the four configurations have observed triad means
within 0.021 points. No overall pairwise difference survives correction, and
v2's mean (0.864) is similar to the configured native baseline's (0.862). This does
not establish equivalent performance or imply that retrieval policy cannot
affect other benchmarks. The supported efficiency finding is that v2 obtains
these observed scores with no query-side keyword LLM, a 3.58× smaller candidate
pool and 2.44× lower recorded initial-attempt method latency than this native
configuration. Wider hybrid retrieval also obtains a similar observed mean,
so the efficiency advantage over native LightRAG is not unique to graph expansion.

### 8.2 Comparison with wider hybrid retrieval

V2's observed triad mean exceeds hybrid_ce by +0.021, with unadjusted p=0.012
(Holm-adjusted p=0.072 across all six overall comparisons). The nominal
difference does not survive correction. Hybrid_ce is a system control, not an
isolated expansion-off ablation: it uses deeper BM25/vector retrieval and
chunks-only synthesis, whereas v2 uses graph expansion and graph descriptions.
The comparison therefore does not identify expansion's individual effect.
V2's contribution in this experiment is its retrieval-efficiency profile
relative to the configured native baseline, rather than a demonstrated triad gain.

### 8.3 Where the graph methods differ

Both graph configurations have **higher observed overall groundedness**
(v2 0.725, native 0.722) than naive_ce and hybrid_ce (0.689 / 0.686) in this
same-run comparison. Groundedness depends on both supplied evidence and answer
synthesis; this ordering does not isolate the effect of graph expansion.

V2 has the highest observed cross_document mean (0.831), with a small lead over
native LightRAG (0.823). Native leads same_document and paraphrase, while v2
leads lookup. **There is no supported multi-hop improvement claim:** the
nongraph controls have higher observed multi_hop means than either graph method.
No v2-versus-native category comparison survives correction. Candidate
selection, description construction and synthesis all differ or interact, so
these observations do not identify a mechanism or establish category-specific
superiority.

### 8.4 Why no golden-answer metric

The report uses the standard TruLens RAG triad consistently across methods.
The separate agreement feedback uses a custom prompt outside that framework,
so it is omitted from this evaluation. This choice defines the reported outcome
as triad performance, rather than reference-answer agreement. Both groundedness
and answer relevance depend on synthesis as well as retrieval; selecting the
triad does not isolate retrieval quality from generator behavior.

---

## 9. System Design Details

### 9.1 Models

| Component | Model | Role |
|-----------|-------|------|
| Embeddings | `BAAI/bge-m3` (1024-d) | Dense vectors for all methods |
| Answer synthesis | `openai/gpt-oss-20b` (Groq) | Generate answers from context |
| Judge | `openai/gpt-oss-120b` (Groq, TruLens) | Score the RAG triad |
| Cross-encoder | `BAAI/bge-reranker-v2-m3` | Candidate reranking for all methods |
| Graph extraction (ours) | `qwen/qwen3.8-27b` (Groq) | Own `graph.json` (dormant path) |
| LightRAG graph extraction | `qwen/qwen3.8-27b` (Groq) | Native LightRAG's graph |
| LightRAG keyword extraction | `openai/gpt-oss-20b` (Groq) | Native baseline's per-query keyword call |

### 9.2 Configuration (frozen for the run)

| Knob | Value |
|------|-------|
| Chunk grouping target / overlap | 512 / 80 characters |
| V2 dense / BM25 seed-retriever depths | 6 / 6 |
| naive_ce dense candidate depth | 28 |
| hybrid_ce dense / BM25 candidate depths | 28 / 28 |
| Candidate cap for our three methods (`lh_pool_cap`) | 28 |
| Maximum final chunk budget (`lh_topn`) | 10 |
| LightRAG-Hybrid seed depth (`lh_seed_k`) | 10 |
| Seed-linked anchor cap (`lh_seed_entity_cap`) | 14 |
| Neighbours per anchor / source chunks per neighbour (`lh_neighbour_cap`) | 2 / 2 |
| Anchor ordering | Query/entity cosine → supporting seed RRF sum → identifier |
| Neighbour ordering | Query/relation cosine → neighbour/entity cosine → identifier |
| Neighbour-source and overflowing-pool ordering | Query/chunk cosine → chunk identifier |
| Relation-source expansion | All relations incident to selected anchors |
| Graph-description ordering | Query/entity or query/relation cosine (§4.3) |
| Approximate graph-text budgets (entity/relation/total) | 6000 / 8000 / 14000 |
| V2 graph-description overflow | Skip whole non-fitting records; continue packing |
| Native LightRAG `chunk_top_k` | 10 |
| Native LightRAG `top_k` / `related_chunk_number` | 40 / 5 (defaults) |
| Fallback `max_completion_tokens` / attempts | 8192 / 4 |

### 9.3 Storage artifacts

| Artifact | Contents |
|----------|----------|
| `chunks.json` | Chunk text, embeddings, metadata (dict-keyed by `doc_id` for incremental ingest) |
| `images.json` | 224 figure records with `linked_chunk_id` back-references |
| `lightrag_data/` | Native LightRAG stores (JsonKV, NetworkX graph, NanoVectorDB) |
| `storage/vector_store.json` | LlamaIndex persisted vector index |
| `storage/bm25_store/` | Persisted BM25 index (+ corpus-hash sentinel) |
| `evaluation/results_*.json` | Per-cell scores, context, retrieved ids, efficiency + timing |

---

## 10. Limitations & Future Work

- **Sample size and inference.** 100 questions across 5 categories (n=10–40)
  support preliminary observations. None of the reported overall or
  v2-versus-native category comparisons survives its respective
  multiple-comparison correction; non-significance does not establish equivalence.
- **Single judge configuration.** Scores use `gpt-oss-120b` through TruLens;
  no inter-judge reliability study yet.
- **Groundedness is the weakest axis** for every method (0.686–0.725) — answers
  are on-topic and relevant, but a meaningful fraction of claims are not fully
  supported by the retrieved context. This can arise from missing evidence or
  synthesis beyond the evidence; the scores do not isolate the cause.
- **System comparison.** Shared chunk limits do not equalize total context
  tokens. V2's observed improvement over hybrid_ce does not survive correction;
  their comparison changes both candidate generation and graph-text inclusion.
- **Configuration-specific efficiency.** The speed ratio excludes additional
  synthesis attempts and compares a capped v2 pool against native LightRAG's
  default retrieval depths. It does not establish an optimum for either system.
- **Images are dormant.** Descriptions are not in chunk text and images are not
  scored; figure retrieval quality is unmeasured (iteration 3).
- **Retrieval metrics deferred.** Chunk-level Recall@k / nDCG / MRR against the
  golden source-chunk labels are not reported here (iteration 3).
- **Run-to-run variation.** Generated answers, judge feedback and remote latency
  vary. Same-run interleaving improves comparability without eliminating these
  effects or order bias; results from separate runs should not be mixed as a
  reproducible method comparison.

### Future directions

- Planned chunk-level retrieval evaluation.
- Images as a first-class retrieval feature (correct figures for a query;
  fix low-quality vision descriptions).
- Incremental graph merge and a real vector store (pgvector).
- Scale to ~100+ reviewed questions and add an inter-judge reliability check.

---

## 11. Conclusion

In this preliminary system-vs-system comparison over 100 ECE questions, four
retrieval configurations sharing models, cross-encoder and a maximum budget
of 10 final chunks have observed triad means of 0.851 / 0.843 / 0.864 / 0.862
in one question-interleaved evaluation.
**LightRAG-Hybrid v2 and the configured native LightRAG baseline achieve similar
observed means**, with no detected paired difference; this does not
establish equivalence. Both graph methods have higher observed groundedness
than the nongraph controls, and v2 has the highest observed cross-document mean.
The results do not support a multi-hop advantage.
V2 removes the per-query keyword LLM, reranks **3.58× fewer candidates**
(23.03 vs 82.43), and records **2.44× lower initial-attempt method
latency** (3.29 s vs 8.06 s), under the timing convention in §6.4. These are
distinct retrieval-efficiency advantages against the pinned native baseline
with default retrieval depths. V2's observed triad improvement over
wider hybrid retrieval does not survive correction, and that system comparison
does not isolate graph expansion's individual effect. Further study is needed
to establish how these observations generalize beyond this corpus, benchmark
and configuration.

---

## References

1. Lewis, P., et al. (2020). "Retrieval-Augmented Generation for
   Knowledge-Intensive NLP Tasks." *NeurIPS* 33.
2. Guo, Z., et al. (2024). "LightRAG: Simple and Fast Retrieval-Augmented
   Generation." *arXiv:2410.05779*.
3. Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). "Reciprocal Rank
   Fusion outperforms Condorcet and individual Rank Learning Methods." *SIGIR*.
4. Robertson, S. E., & Walker, S. (1994). "Some Simple Effective Approximations
   to the 2-Poisson Model." *SIGIR*.
5. Chen, J., et al. (2023). "BGE M3-Embedding." *arXiv:2402.03216*.
6. Xiao, S., et al. (2023). "C-Pack: Packaged Resources To Advance General
   Chinese Embedding." *arXiv:2309.07597*.
7. TruLens. "RAG Triad feedback functions (groundedness, answer relevance,
   context relevance)."
8. OpenDataLoader. "Hybrid Mode Documentation." https://opendataloader.org/docs/hybrid-mode
9. LlamaIndex. "QueryFusionRetriever / Reciprocal Rerank Fusion."
