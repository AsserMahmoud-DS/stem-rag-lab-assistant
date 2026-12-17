# STEM RAG Lab Assistant

An experiment harness for comparing retrieval-augmented generation (RAG)
methods on electrical and computer engineering course material. It separates
corpus processing, retrieval, answer synthesis, and evaluation so new methods
can be compared against the same controls.

## Completed study

[Iteration 2: LightRAG-Hybrid](experiments/iter2/README.md) compares four
retrieval methods over 15 PDFs and 100 questions. The experiment page includes
its scorecard, report, dataflow, code provenance, and a text-free results export.
You can verify the saved scores offline without model credentials or course data.

## Development

Use Python 3.12 and `uv`; install the locked project environment with
`uv sync --locked`. Start future work from `main` after the closeout lands.

- [Corpus processing](src/stem_rag_lab_assistant/corpus)
- [Retrieval methods](src/stem_rag_lab_assistant/methods)
- [Evaluation](src/stem_rag_lab_assistant/evaluation)
- [Tests](tests)

Corpus files, materialized indexes, and raw runs are local inputs, not part of
Git. See the [experiment dataflow](experiments/iter2/dataflow.md) for the paths
and the [experiment README](experiments/iter2/README.md) for the archive layout.
