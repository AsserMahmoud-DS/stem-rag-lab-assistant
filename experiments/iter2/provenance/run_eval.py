"""Frozen, fresh four-method rerun with run-scoped observability."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import subprocess
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent.parent
load_dotenv(ROOT / ".env")
os.environ["LIGHTRAG_ENABLE_LLM_CACHE"] = "false"

from stem_rag_lab_assistant.config import config_snapshot
from stem_rag_lab_assistant.corpus.ingest import load_corpus_hash
from stem_rag_lab_assistant.evaluation import judge, run_eval as evaluator, sidecar
from stem_rag_lab_assistant.evaluation.retry import run_with_retry
from stem_rag_lab_assistant.hashing import dataset_hash

METHODS = ["naive_ce", "hybrid_ce", "lightrag_hybrid_v2", "lightrag_ce"]
METRICS = ("groundedness", "answer_relevance", "context_relevance")
EVAL = ROOT / "src/stem_rag_lab_assistant/evaluation"
ACTIVE = [EVAL / f"results_{method}.json" for method in METHODS]
MANIFEST = RUN / "manifest.json"
LOCK = threading.Lock()
CURRENT: dict[str, str] = {}


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, data: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def append(name: str, record: dict[str, Any]) -> None:
    with LOCK:
        with (RUN / name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def protected_check(state: dict[str, Any]) -> None:
    changed = [name for name, expected in state["protected_files"].items()
               if digest(ROOT / name) != expected]
    if changed:
        raise RuntimeError(f"Frozen artifacts changed: {changed}")


def prepare() -> None:
    if MANIFEST.exists():
        raise RuntimeError("Run already prepared")
    prior = json.loads((ROOT / "runs/v2_relevance_fix_20261013T104043Z/manifest.json").read_text())
    names = set(prior["protected_files"])
    names.update(subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0"))
    names.add("tests/test_eval_metrics.py")
    names.discard("")
    active_names = {str(path.relative_to(ROOT)) for path in ACTIVE}
    for path in ROOT.glob("reports/**/*"):
        if path.is_file():
            names.add(str(path.relative_to(ROOT)))
    comparison = EVAL / "comparison.json"
    if comparison.exists():
        names.add(str(comparison.relative_to(ROOT)))
    for path in ACTIVE:
        names.add(str(path.relative_to(ROOT)))
    backup_hashes = {}
    for name in sorted(names):
        path = ROOT / name
        if not path.is_file():
            continue
        target = RUN / "archive_before_run" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        backup_hashes[name] = digest(path)
        assert digest(target) == backup_hashes[name]
    patch = subprocess.check_output([
        "git", "diff", "--binary", "HEAD", "--", "src/stem_rag_lab_assistant/evaluation",
        "tests/test_run_eval_order.py"], cwd=ROOT)
    (RUN / "implementation.patch").write_bytes(patch)
    questions = json.loads((ROOT / "dataset/questions_dataset/dataset.json").read_text())["questions"]
    ids = [question["question_id"] for question in questions]
    assert len(ids) == len(set(ids)) == 100
    assert METHODS == evaluator.METHOD_NAMES
    from stem_rag_lab_assistant.evaluation.aggregate import METRICS as aggregation_metrics
    assert METRICS == aggregation_metrics
    for path in ACTIVE:
        data = json.loads(path.read_text())
        assert len(data["results"]) == 100
        assert {row["question_id"] for row in data["results"]} == set(ids)
        assert data["corpus_hash"] == load_corpus_hash()
        assert data["dataset_hash"] == dataset_hash(questions)
    packages = {name: importlib.metadata.version(name) for name in (
        "trulens-core", "trulens-feedback", "trulens-providers-litellm", "litellm", "nltk",
        "lightrag-hku", "groq")}
    state = {
        "status": "prepared", "created_at": stamp(), "branch": subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "launcher_sha256": digest(Path(__file__)), "implementation_patch_sha256": digest(RUN / "implementation.patch"),
        "config": config_snapshot(), "package_versions": packages, "methods": METHODS,
        "metrics": METRICS, "question_ids": ids, "question_count": 100, "cell_count": 400,
        "corpus_hash": load_corpus_hash(), "dataset_hash": dataset_hash(questions),
        "native_keyword_response_cache": False, "native_startup_ingest": False,
        "protected_files": {name: h for name, h in backup_hashes.items() if name not in active_names},
        "archived_files": backup_hashes, "active_results": sorted(active_names),
        "report_updates": False, "comparison_updates": False,
    }
    save(MANIFEST, state)
    protected_check(state)
    for path in ACTIVE:
        assert digest(path) == backup_hashes[str(path.relative_to(ROOT))]
    for path in ACTIVE:
        path.unlink()
    print("Archived and verified existing artifacts; prepared 100 questions x 4 methods x 3 metrics")


def usage_record(transport: str, model: str, response: Any, label: dict[str, str], call_id: str | None = None) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    data = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
    normalized_model = model.removeprefix("groq/")
    input_tokens = int(data.get("prompt_tokens", 0) or 0)
    output_tokens = int(data.get("completion_tokens", 0) or 0)
    details = data.get("prompt_tokens_details") or {}
    cached_tokens = min(input_tokens, int(details.get("cached_tokens", 0) or 0))
    rates = {"openai/gpt-oss-20b": (0.075, 0.0375, 0.30), "openai/gpt-oss-120b": (0.15, 0.075, 0.60)}
    rate = rates.get(normalized_model)
    cost = ((input_tokens - cached_tokens) * rate[0] + cached_tokens * rate[1] + output_tokens * rate[2]) / 1e6 if rate else None
    append("api_usage.jsonl", {**label, "completed_at": stamp(), "transport": transport,
           "model": normalized_model, "call_id": call_id, "usage": data, "estimated_cost_usd": cost})


def install_observability() -> None:
    import litellm
    from litellm.integrations.custom_logger import CustomLogger
    from groq.resources.chat.completions import AsyncCompletions, Completions

    class UsageLogger(CustomLogger):
        def __init__(self):
            super().__init__()
            self.labels = {}

        def log_pre_api_call(self, model, messages, kwargs):
            with LOCK:
                self.labels[kwargs.get("litellm_call_id")] = dict(CURRENT)

        def log_success_event(self, kwargs, response_obj, start_time, end_time):
            try:
                with LOCK:
                    label = self.labels.pop(kwargs.get("litellm_call_id"), dict(CURRENT))
                usage_record("litellm", kwargs.get("model", ""), response_obj, label,
                             kwargs.get("litellm_call_id"))
            except Exception as exc:
                logging.error("Usage capture failed: %s", type(exc).__name__)

    litellm.callbacks.append(UsageLogger())
    sync_create = Completions.create
    async_create = AsyncCompletions.create

    def traced_sync(self, *args, **kwargs):
        label = dict(CURRENT)
        response = sync_create(self, *args, **kwargs)
        usage_record("groq_sdk", kwargs.get("model", ""), response, label, getattr(response, "id", None))
        return response

    async def traced_async(self, *args, **kwargs):
        label = dict(CURRENT)
        response = await async_create(self, *args, **kwargs)
        usage_record("groq_sdk", kwargs.get("model", ""), response, label, getattr(response, "id", None))
        return response

    Completions.create = traced_sync
    AsyncCompletions.create = traced_async
    functions = {
        "groundedness": ("groundedness_measure_with_cot_reasons", lambda args: {"source": args[0], "statement": args[1]}),
        "answer_relevance": ("relevance_with_cot_reasons", lambda args: {"prompt": args[0], "response": args[1]}),
        "context_relevance": ("context_relevance_with_cot_reasons", lambda args: {"question": args[0], "context": args[1]}),
    }

    def feedback(metric, provider_method, arguments):
        def evaluate(*args):
            CURRENT["stage"] = metric
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = run_with_retry(getattr(judge._get_provider(), provider_method), **arguments(args))
            score = judge._normalize(result)
            raw_score, reasons = result if isinstance(result, tuple) else (result, None)
            append("judge_feedback.jsonl", {**CURRENT, "completed_at": stamp(), "score": float(raw_score),
                   "reasons": reasons, "warnings": [str(w.message) for w in caught],
                   "latency_ms": round((time.perf_counter() - start) * 1000, 1)})
            return score
        return evaluate

    for metric, (provider_method, arguments) in functions.items():
        setattr(evaluator, f"judge_{metric}", feedback(metric, provider_method, arguments))
    original = evaluator._run_single_question

    def cell(method, answer_func, question):
        CURRENT.clear()
        CURRENT.update(method=method, question_id=question["question_id"], stage="answer_and_retrieval")
        record = original(method, answer_func, question)
        assert set(record["scores"]) == set(METRICS)
        append("completed_cells.jsonl", {"method": method, "question_id": question["question_id"],
               "completed_at": stamp(), "method_latency_ms": record["latency_ms"]["method_latency_ms"]})
        return record

    evaluator._run_single_question = cell
    sidecar._SIDECAR_PATH = RUN / "runs_sidecar.jsonl"


def freeze_native_startup() -> None:
    from stem_rag_lab_assistant.methods import lightrag_baseline as baseline
    original = baseline._init_lightrag

    async def initialize():
        original_insert = baseline.LightRAG.ainsert

        async def reuse_index(self, *args, **kwargs):
            texts = args[0] if args else kwargs.get("input")
            ids = kwargs.get("ids")
            chunks = json.loads((ROOT / "chunks.json").read_text())
            expected = {c["chunk_id"]: c["text"] for d in chunks["docs"].values() for c in d["chunks"]}
            assert dict(zip(ids, texts, strict=True)) == expected
            logging.info("Frozen native index reused: startup insertion bypassed; query path unchanged")

        baseline.LightRAG.ainsert = reuse_index
        try:
            return await original()
        finally:
            baseline.LightRAG.ainsert = original_insert

    baseline._init_lightrag = initialize


def run() -> None:
    state = json.loads(MANIFEST.read_text())
    assert digest(Path(__file__)) == state["launcher_sha256"]
    assert config_snapshot() == state["config"]
    assert load_corpus_hash() == state["corpus_hash"]
    questions = json.loads((ROOT / "dataset/questions_dataset/dataset.json").read_text())["questions"]
    assert dataset_hash(questions) == state["dataset_hash"]
    protected_check(state)
    expected_dates = state.get("method_eval_dates", {})
    for path in ACTIVE:
        if path.exists():
            data = json.loads(path.read_text())
            assert state["status"] != "prepared", "Fresh run has unexpected old results"
            assert data["eval_date"] == expected_dates[data["method"]]
            assert data["config"] == state["config"]
            assert all(set(r["scores"]) == set(METRICS) for r in data["results"])
    original_save = evaluator._save_results

    def save_checkpoint(method, data):
        original_save(method, data)
        state.setdefault("method_eval_dates", {})[method] = data["eval_date"]
        state.setdefault("completed_by_method", {})[method] = len(data["results"])
        save(MANIFEST, state)

    evaluator._save_results = save_checkpoint
    install_observability()
    freeze_native_startup()
    state.update(status="running", pid=os.getpid(), last_started_at=stamp())
    state.setdefault("started_at", stamp())
    save(MANIFEST, state)
    logging.info("Fresh interleaved run: 100 questions, four methods, triad only; source frozen, no report updates")
    try:
        evaluator.run_eval(dataset=questions, methods=METHODS)
        for path in ACTIVE:
            data = json.loads(path.read_text())
            rows = data["results"]
            assert len(rows) == len({r["question_id"] for r in rows}) == 100
            assert {r["question_id"] for r in rows} == set(state["question_ids"])
            assert data["config"] == state["config"]
            for record in rows:
                assert set(record["scores"]) == set(METRICS)
                assert all(math.isfinite(s["score"]) and 0 <= s["score"] <= 1 for s in record["scores"].values())
                assert len(record["retrieved_chunk_ids"]) == len(set(record["retrieved_chunk_ids"])) <= 10
                assert record["efficiency"]["pre_ce_candidates"] >= len(record["retrieved_chunk_ids"])
                if data["method"] != "lightrag_ce":
                    assert record["efficiency"]["pre_ce_candidates"] <= 28
                    assert record["efficiency"]["retrieval_llm_calls"] == 0
                else:
                    assert record["efficiency"]["retrieval_llm_calls"] >= 1
            (RUN / path.name).write_bytes(path.read_bytes())
        protected_check(state)
        state.update(status="complete", completed_at=stamp(), completed_cells=400,
                     result_hashes={path.name: digest(path) for path in ACTIVE})
        save(MANIFEST, state)
        logging.info("Complete: 400 cells saved; frozen inputs and reports unchanged")
    except BaseException as exc:
        message = str(exc)
        key = os.getenv("GROQ_API_KEY", "")
        if key:
            message = message.replace(key, "[REDACTED]")
        state.update(status="stopped", stopped_at=stamp(), error_type=type(exc).__name__, error=message[:500])
        save(MANIFEST, state)
        logging.error("Run stopped, checkpoints preserved: %s", message)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(RUN / "run.log", encoding="utf-8")])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    if args.prepare:
        prepare()
    else:
        run()
