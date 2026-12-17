# Iteration 2 experiment snapshot

This snapshot documents the completed October 13, 2026 run
`four_method_triad_rerun_20261013T142603Z`. It records the existing results;
no experiment was rerun to prepare it. The verified merge into `iter2` is
`66694772bf0ac8f9016eaa05ee87d32a319babab`; `iter2-paper` is the intended
submission tag for that commit.

## Code that ran

| Commit | Role |
|---|---|
| `1ffa585e57bc14177834707215851b8e463d76f6` | Rank LightRAG-Hybrid v2 expansion by query relevance. |
| `54f0b299a8242632ffd6fa9ec2a46af99c39adbb` | Rank and pack v2 graph descriptions. |
| `1db1ee54329bdd167ffbaa258c6fef9fae4604c9` | Add ranking and budget regression tests; this is the manifest's source commit. |
| `5ff0e978d9b51b7712469789c8c32cc87a2334d4` | Preserve the triad-only evaluation changes that were uncommitted during the run. |

The run used the manifest's source commit **plus** the then-uncommitted
triad-only evaluation changes. The four tracked changes match the archived
`implementation.patch`, and `tests/test_eval_metrics.py` matches its manifest
checksum. The evaluation commit preserves those files; it does not represent
an evaluation performed after the run. This snapshot and the README are
post-run documentation.

## Frozen dataset and protocol

- Dataset: `dataset/questions_dataset/dataset.json` (also preserved at the
  same relative path under the run's `archive_before_run/`).
- Dataset file SHA-256:
  `12eb845c821238f880ca8ae1284a09e3e3285b9fb0315f32c5d9d910a7182d53`.
- Dataset content identifier (`dataset_hash`):
  `sha256:694b09a9e1b7320dc83b5679fc19e92b43a75d8c03221cfef5d4939bbc99c0ca`.
- Corpus content identifier (`corpus_hash`, 15 ECE PDFs, 408 chunks):
  `sha256:15f8c45f2f29c330d490962bd2d13b1f3796450c02d4eb4649ff0a6dc3c714f1`.

The four methods evaluated the same 100 question IDs (`Q001`–`Q100`),
interleaved by question, for 400 method–question cells. The reported score is
the mean of TruLens groundedness, answer relevance, and context relevance
(0–1), using the final answers after any fallback. Each method returned 10
chunks per question. The graph methods also supplied graph descriptions, so
context tokens were not equalized.

The triad does not measure agreement with a reference answer. Its mean is not
a correctness score and is not directly comparable with historical means
that include ground-truth agreement as a fourth metric.

## Saved results and evidence

The filenames below are relative to the original local run directory
`runs/four_method_triad_rerun_20261013T142603Z/`. The raw result hashes match
the original manifest. The [derived export](results/per_question.csv) can be
used to verify means without access to those private files or any model calls.

| Result file | SHA-256 | Mean triad |
|---|---|---:|
| `results_naive_ce.json` | `7d5a7f1d120a21b4e7fe2a375b4836ad1e8f01b91d4b1f350a784bfb65532665` | 0.851 |
| `results_hybrid_ce.json` | `a61305d0fa2baab27db4dc715612a1528eae65f196b1f739ff8fc8c8d2b5bd1a` | 0.843 |
| `results_lightrag_hybrid_v2.json` | `9ee4a5456ac736876b0d7300c1168711eb6a4245ddc0ba512c8ec8d59b56bdb9` | 0.864 |
| `results_lightrag_ce.json` | `7ec62fef5e9a43d1dfaf1741d91cf15a70c992928517d7fe2243e3d5a15b8e57` | 0.862 |

| Provenance file | SHA-256 |
|---|---|
| [`manifest.json` (archived as `.json.txt`)](provenance/manifest.json.txt) | `1fdc159c66a911de4e570b20611e70d05a7da0bcb06eb36975465c48ad510111` |
| [`run_eval.py` (archived launcher)](provenance/run_eval.py) | `0a19317fdae4be7af9ab09721709cf0740664f55cb0aaa9b954d3f5e8b39b196` |
| [`implementation.patch`](provenance/implementation.patch) | `10526e67a0836623bc5ad795f523c73dde1f2065d681f767ab67888580e75c92` |

The manifest records model and package versions, run settings, and hashes of
protected inputs. Its `reports/system_report.md` checksum refers to the
**pre-run** version under `archive_before_run/`; the tracked
[final report](system_report.md) has SHA-256
`ea3cd94f4864a724cf56dad1509cb94bd89a24ba574908469203aa5ed2cf0927`.

Git records the code, this inventory, and the final report, but not the raw
results, dataset, course PDFs, corpus, or indices. Those files are retained
locally; any distribution of the artifact bundle requires a separate access
and sharing decision. Raw results include retrieved course text.
