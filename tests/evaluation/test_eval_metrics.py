"""Triad-only evaluation and compatibility with historical four-metric records."""

from __future__ import annotations

import copy

import pytest

from stem_rag_lab_assistant.evaluation import aggregate, fallback, judge, run_eval


TRIAD = ("groundedness", "answer_relevance", "context_relevance")


def test_new_evaluation_calls_only_triad_judges(monkeypatch):
    calls = []

    def feedback(name):
        def evaluate(*args):
            calls.append(name)
            return {"score": 0.5, "reason": "supported"}

        return evaluate

    for metric in TRIAD:
        monkeypatch.setattr(run_eval, f"judge_{metric}", feedback(metric))

    def forbidden_gt(*args):
        pytest.fail("New evaluations must not call the GT judge")

    monkeypatch.setattr(judge, "judge_ground_truth_agreement", forbidden_gt)
    monkeypatch.setattr(run_eval, "attach_images", lambda *args, **kwargs: [])
    monkeypatch.setattr(run_eval, "log_cell", lambda **kwargs: None)
    question = {"question_id": "Q1", "question": "question", "category": "lookup", "golden_answer": "golden"}
    record = run_eval._run_single_question(
        "naive_ce",
        lambda query: {"answer": "answer", "context": "context", "retrieved_chunks": [], "latency_ms": 1},
        question,
    )
    assert calls == list(TRIAD)
    assert set(record["scores"]) == set(TRIAD)
    assert record["golden_answer"] == "golden"


@pytest.mark.parametrize("historical_gt", [False, True])
def test_fallback_preserves_metric_set(monkeypatch, historical_gt):
    calls = []

    def feedback(name):
        def evaluate(*args):
            calls.append(name)
            return {"score": 0.5}

        return evaluate

    for metric in (*TRIAD, "ground_truth_agreement"):
        monkeypatch.setattr(judge, f"judge_{metric}", feedback(metric))
    metrics = (*TRIAD, "ground_truth_agreement") if historical_gt else TRIAD
    record = {"question": "question", "context": "context", "golden_answer": "golden",
              "scores": {metric: {"score": 0} for metric in metrics}}
    fallback._rejudge(record, "rescued answer")
    assert calls == list(metrics)
    assert set(record["scores"]) == set(metrics)


def test_aggregation_accepts_triad_and_historical_records(monkeypatch, tmp_path):
    rows = [
        {"question_id": "Q002", "category": "cross_document", "retrieved_chunk_ids": ["chunk"],
         "latency_ms": {"method_latency_ms": 1},
         "scores": {metric: {"score": score} for metric, score in zip(TRIAD, (0.2, 0.4, 0.6))}},
        {"question_id": "Q003", "category": "same_document", "retrieved_chunk_ids": ["chunk"],
         "latency_ms": {"method_latency_ms": 1},
         "scores": {metric: {"score": score} for metric, score in zip(TRIAD, (0.4, 0.6, 0.8))}},
    ]
    historical = copy.deepcopy(rows)
    for record in historical:
        record["scores"]["ground_truth_agreement"] = {"score": 1}
    data = {"new": rows, "historical": historical}
    monkeypatch.setattr(aggregate, "_load_results", lambda method: {
        "results": data[method], "corpus_hash": "corpus", "dataset_hash": "dataset"})
    monkeypatch.setattr(aggregate, "config_snapshot", lambda: {})
    comparison = aggregate.compute_comparison(methods=list(data), output_path=tmp_path / "comparison.json")
    assert aggregate.METRICS == TRIAD
    for method in data:
        assert comparison["overall"][method]["mean"] == 0.5
        assert "ground_truth_agreement" not in comparison["overall"][method]
        assert comparison["per_category"]["cross_document"][method] == 0.4
        assert comparison["per_category"]["same_document"][method] == 0.6
