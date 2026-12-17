# Iteration 2 · LightRAG-Hybrid

**15 ECE PDFs · 408 chunks · 100 questions · 4 retrieval methods**

Can hybrid lexical and vector retrieval drive graph expansion without a
query-time keyword model? On this benchmark, LightRAG-Hybrid v2 scored 0.864 on
the TruLens triad versus 0.862 for the configured native LightRAG baseline. It
also reranked fewer candidates and had lower recorded initial-attempt latency.

```mermaid
flowchart LR
    Q[Question] --> S[BM25 and vector seeds]
    S --> G[One hop over the persisted LightRAG graph]
    G --> C[Cross-encoder: up to 10 chunks]
    C --> A[Shared answer model: chunks and graph descriptions]
    A --> T[TruLens triad]
```

The diagram shows v2. Native LightRAG uses the same graph but starts with a
keyword model call; the two non-graph controls provide only chunk text.

| Method | Triad mean | Mean reranker candidates | Retrieval LLM calls/query | Initial-attempt latency |
|---|---:|---:|---:|---:|
| Dense vector (`naive_ce`) | 0.851 | 28.00 | 0 | 3.35 s |
| BM25 + vector (`hybrid_ce`) | 0.843 | 28.00 | 0 | 3.28 s |
| LightRAG-Hybrid v2 | 0.864 | 23.03 | 0 | 3.29 s |
| Native LightRAG (`lightrag_ce`) | 0.862 | 82.43 | 1 | 8.06 s |

The latency comparison excludes the first question (`Q001`), judging, and
fallback attempts. Shared chunk limits do not match total context tokens. No
overall pairwise score difference survived multiple-comparison correction;
that does not establish equivalence. The measured efficiency difference is
between these configurations, not an isolated effect of removing the keyword
call. The triad measures grounding and relevance, not answer correctness
against a reference.

## Read or verify

- [System report](system_report.md) — protocol, results, and limitations.
- [Dataflow](dataflow.md) — how corpus preparation, retrieval, and evaluation fit together.
- [Snapshot](SNAPSHOT.md) — the run ID, original commits, dataset identifiers, and source-result hashes.
- [Per-question results](results/per_question.csv) and [summary](results/summary.csv) — identifiers, numeric scores, timings and counts only; no question text, answers, contexts, or retrieved chunk IDs.
- [Provenance](provenance/) — the original manifest, launcher and implementation patch, kept byte-for-byte. `manifest.json.txt` is the original JSON with a suffix that avoids changing the repository-wide JSON ignore rule. The launcher is historical evidence, not a verification command.

From this directory, run `sha256sum -c SHA256SUMS` to check the package and
`python verify_results.py` to verify the exported rows and regenerate the
summary in memory. No project dependencies, API calls, or experiment rerun are
needed. With the local private run, use
`python verify_results.py --source runs/private/workspace/runs/four_method_triad_rerun_20261013T142603Z`
to check raw result hashes and match every exported value to its source.

## Local evidence and restore

`runs/private/` under this directory is ignored by the existing `runs/` rule.
Its `workspace/` directory preserves repo-relative paths for the moved final run,
four active raw result copies, chunks, images, parsed documents, and vector and
lexical indexes. The frozen question dataset and its 15 source PDFs were
copied; the originals and the root `lightrag_data/` were left in place.

From `runs/private/`, check the unpacked archive with
`sha256sum --quiet -c WORKSPACE_SHA256SUMS` or the compressed backup with
`sha256sum -c SHA256SUMS`. The backup includes the pre-run input archive, which
also contains a frozen copy of the LightRAG graph. Neither local archive is a
Git deliverable.

For an authorized restore, use a separate checkout of the frozen `iter2` merge
commit named in the snapshot. Extract the private bundle outside that checkout
first. Restore the dataset, chunks, images, `storage/`, and `lightrag_data/`
from `archive_before_run/` into the **same repo-relative paths**. Supporting
PDFs belong in `dataset/` and parsed documents in `loaded_data/`. The archived
run's **final** raw result files, not its pre-run outputs, correspond to this
report. To use the repository's aggregation tool, place copies under
`src/stem_rag_lab_assistant/evaluation/` in that separate checkout. Do not
extract over a working checkout or run the archived launcher to check the study.
