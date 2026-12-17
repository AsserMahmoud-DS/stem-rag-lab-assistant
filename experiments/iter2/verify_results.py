"""Verify or export the frozen Iteration 2 scores without running any models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
METRICS = ("groundedness", "answer_relevance", "context_relevance")
TIMES = ("method_latency_ms", "judge_latency_ms", "total_latency_ms")
COUNTS = ("n_retrieved_chunks", "pre_ce_candidates", "retrieval_llm_calls")
FIELDS = ("method", "question_id", "category", *METRICS, *TIMES, *COUNTS)
CATEGORIES = {
    "cross_document": 40,
    "multi_hop": 20,
    "same_document": 20,
    "lookup": 10,
    "paraphrase": 10,
}


def source_rows(source: Path, manifest: dict) -> list[dict[str, str]]:
    """Project raw cells onto an explicit allowlist, never copying text fields."""
    exported = []
    for method in manifest["methods"]:
        name = f"results_{method}.json"
        content = (source / name).read_bytes()
        actual = "sha256:" + hashlib.sha256(content).hexdigest()
        if actual != manifest["result_hashes"][name]:
            raise ValueError(f"Hash mismatch: {name}")
        result = json.loads(content)
        if any(result[key] != manifest[key] for key in ("dataset_hash", "corpus_hash")):
            raise ValueError(f"Input identifier mismatch: {name}")
        for row in result["results"]:
            if set(row["scores"]) != set(METRICS):
                raise ValueError(f"Unexpected metric set: {name}")
            values = (
                method, row["question_id"], row["category"],
                *(row["scores"][key]["score"] for key in METRICS),
                *(row["latency_ms"][key] for key in (*TIMES, COUNTS[0])),
                *(row["efficiency"][key] for key in COUNTS[1:]),
            )
            exported.append(dict(zip(FIELDS, map(str, values), strict=True)))
    return exported


def summarize(rows: list[dict[str, str]], manifest: dict) -> list[dict[str, str]]:
    if len(rows) != manifest["cell_count"] or any(set(row) != set(FIELDS) for row in rows):
        raise ValueError("Incorrect cell count or export schema")
    summary = []
    categories = None
    for method in manifest["methods"]:
        cells = [row for row in rows if row["method"] == method]
        if [row["question_id"] for row in cells] != manifest["question_ids"]:
            raise ValueError(f"Question coverage mismatch: {method}")
        labels = [row["category"] for row in cells]
        if Counter(labels) != CATEGORIES or (categories is not None and labels != categories):
            raise ValueError(f"Category mismatch: {method}")
        categories = labels
        for row in cells:
            if any(not 0 <= float(row[key]) <= 1 for key in METRICS):
                raise ValueError(f"Invalid score: {method}")
            if any(not math.isfinite(float(row[key])) or float(row[key]) < 0 for key in TIMES):
                raise ValueError(f"Invalid latency: {method}")
            if any(int(row[key]) < 0 for key in COUNTS):
                raise ValueError(f"Invalid count: {method}")
        latency = mean(float(row[TIMES[0]]) for row in cells if row["question_id"] != "Q001")
        summary.append({
            "method": method,
            "questions": str(len(cells)),
            **{key: f"{mean(float(row[key]) for row in cells):.3f}" for key in METRICS},
            "triad_mean": f"{mean(float(row[key]) for row in cells for key in METRICS):.3f}",
            "mean_pre_ce_candidates": f"{mean(int(row[COUNTS[1]]) for row in cells):.2f}",
            "mean_retrieval_llm_calls": f"{mean(int(row[COUNTS[2]]) for row in cells):.2f}",
            "mean_initial_method_latency_s_excl_q001": f"{latency / 1000:.2f}",
        })
    return summary


def read_csv(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(fields):
            raise ValueError(f"Unexpected CSV header: {path.name}")
        return list(reader)


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Original private run directory")
    parser.add_argument("--export", action="store_true", help="Write both CSVs from --source")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "provenance/manifest.json.txt").read_bytes())
    expected = source_rows(args.source, manifest) if args.source is not None else None
    cells_path, summary_path = (ROOT / "results" / name for name in ("per_question.csv", "summary.csv"))
    if args.export:
        if expected is None:
            parser.error("--export requires --source")
        rows = expected
    else:
        rows = read_csv(cells_path, FIELDS)
    summary = summarize(rows, manifest)
    if args.export:
        write_csv(cells_path, rows)
        write_csv(summary_path, summary)
    if read_csv(summary_path, tuple(summary[0])) != summary or (
        expected is not None and read_csv(cells_path, FIELDS) != expected
    ):
        raise ValueError("CSV does not match the recomputed data")
    for row in summary:
        print(f"{row['method']}: {row['triad_mean']}")
    print(f"Verified {len(rows)} cells across {len(summary)} methods.")


if __name__ == "__main__":
    main()
