"""Evaluation orchestrator (assignment Part D).

Runs V1 (LLM alone), V2 (AskAgent) and V3 (AskAgent + Corrective RAG) over
the 30-question test set, scores answers with the LLM judge, computes all
metrics, and writes:

    evaluation/results/<run_id>/results.jsonl   - one record per question
    evaluation/results/<run_id>/summary.json    - all metrics per version
    evaluation/results/<run_id>/comparison.csv  - metrics x versions table
    reports/results_table.md                    - markdown comparison table
    reports/failure_cases.md                    - 3 lowest-scoring cases

Resume safety: pass the same --run-id after an interruption and finished
questions are skipped (their records already exist). The judge pass is
itself resume-safe.

Usage (see RUN_GUIDE.md Part 12):
    python scripts/run_evaluation.py --versions v1,v2,v3
    python scripts/run_evaluation.py --run-id run_20261127_101500 --resume
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from src.config import PROJECT_ROOT, get_settings, resolve_path
from src.embeddings import get_embedder
from src.logging_config import get_logger, setup_logging
from src.llm_client import BaseLLM, NullLLM, make_llm
from src.graph import AskAgentWorkflow
from src.retrieval import Retriever
from src.vector_store import VectorStore, VectorStoreError
from src.schemas import TestQuestion

from evaluation.baseline import run_v1
from evaluation.judge import Judge
from evaluation.metrics import comparison_table, summarize_version
from evaluation.result_store import ResultStore, create_run
from evaluation.runner import run_agent_version

logger = get_logger("evaluate")


# --------------------------------------------------------------- helpers
def load_questions(path: str | Path) -> List[TestQuestion]:
    """Load and validate data/test_questions.json (30 questions expected)."""
    path = resolve_path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Test questions file not found: {path}. It ships with the "
            "project; do not delete or rename it."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = [TestQuestion.model_validate(item) for item in data]
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate question ids in test_questions.json.")
    counts = {"answerable_from_documents": 0, "requires_tool": 0, "unanswerable": 0}
    for q in questions:
        counts[q.answerability] += 1
    logger.info(
        "Loaded %d questions: %d document, %d tool, %d unanswerable",
        len(questions), counts["answerable_from_documents"],
        counts["requires_tool"], counts["unanswerable"],
    )
    return questions


def load_eval_config() -> Dict:
    path = PROJECT_ROOT / "config" / "evaluation_config.yaml"
    if not path.exists():
        return {"judge": {"enabled": True}, "metrics": {"recall_k": 5}}
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _build_retriever(settings) -> Optional[Retriever]:
    """Load embedder + FAISS index; return None (with log) if not built yet."""
    try:
        embedder = get_embedder(settings.embedding)
    except Exception as exc:  # noqa: BLE001
        logger.error("Embedder unavailable: %s", exc)
        return None
    store_dir = resolve_path(settings.paths.vector_store_dir)
    try:
        store, warnings = VectorStore.load(store_dir, expected_embedder=embedder.name)
    except VectorStoreError as exc:
        logger.error("Vector store unavailable: %s", exc)
        return None
    for warning in warnings:
        logger.warning("%s", warning)
    return Retriever(embedder, store, settings)


def _judge_pass(versions: List[str], store: ResultStore, judge: Judge,
                questions_by_id: Dict[str, TestQuestion],
                retriever: Optional[Retriever], settings) -> None:
    """Attach correctness + faithfulness scores to every record (resumable)."""
    for version in versions:
        for record in store.records_for(version):
            question = questions_by_id.get(record.get("question_id"))
            if question is None:
                continue
            judge_scores = record.get("judge") or {}
            if "correctness" not in judge_scores:
                score = judge.score_correctness(
                    question.question, question.expected_answer,
                    record.get("answer", ""),
                )
                store.update_judge(version, question.id, "correctness",
                                   score.model_dump())
            if "faithfulness" not in judge_scores:
                chunks = []
                if retriever is not None and record.get("queries_used"):
                    try:
                        chunks = retriever.retrieve(
                            record["queries_used"][0],
                            k=settings.retrieval.top_k,
                        )
                    except Exception:  # noqa: BLE001
                        chunks = []
                score = judge.score_faithfulness(record.get("answer", ""), chunks)
                store.update_judge(version, question.id, "faithfulness",
                                   score.model_dump())


def _write_failure_cases(store: ResultStore, questions_by_id, n: int = 3) -> Optional[Path]:
    """Pick the n lowest-scoring judged answers and describe them."""
    scored = []
    for record in store.all_records():
        correctness = (record.get("judge") or {}).get("correctness") or {}
        score = correctness.get("score")
        if isinstance(score, (int, float)) and 1 <= score <= 5:
            scored.append((score, record))
    if not scored:
        return None
    scored.sort(key=lambda pair: pair[0])
    lines = [
        "# Failure cases (lowest-judged answers)",
        "",
        "Produced automatically from the evaluation run. For the report, "
        "explain WHY each failure happened (bad retrieval? missing corpus "
        "document? wrong routing? judge too strict?) using the details "
        "below.",
        "",
    ]
    for rank, (score, record) in enumerate(scored[:n], start=1):
        question = questions_by_id.get(record.get("question_id"))
        lines += [
            f"## Failure {rank} - {record.get('question_id')} "
            f"({record.get('version')}, judge score {score}/5)",
            "",
            f"- **Question:** {record.get('question')}",
            f"- **Expected answer:** {question.expected_answer if question else '?'}",
            f"- **System answer:** {(record.get('answer') or '')[:600]}",
            f"- **Retrieved sources:** "
            f"{record.get('retrieved_titles', [])[:5]}",
            f"- **Retrieval scores:** {record.get('retrieved_scores', [])[:5]}",
            f"- **CRAG actions:** {record.get('crag_actions', [])}",
            f"- **Tools:** {[(t.get('tool_name'), t.get('status')) for t in record.get('tool_results', [])]}",
            f"- **Judge justification:** "
            f"{correctness.get('justification', '') if (correctness := (record.get('judge') or {}).get('correctness')) else ''}",
            f"- **Retries used:** {record.get('retries_used')}",
            "",
        ]
    out = resolve_path("reports") / "failure_cases.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


# --------------------------------------------------------------- main
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the V1/V2/V3 evaluation (assignment Part D)."
    )
    parser.add_argument("--versions", default="v1,v2,v3",
                        help="comma separated: v1,v2,v3")
    parser.add_argument("--run-id", default=None,
                        help="reuse an existing run id to resume it")
    parser.add_argument("--limit", type=int, default=None,
                        help="only run the first N questions (testing)")
    parser.add_argument("--no-judge", action="store_true",
                        help="skip LLM judge scoring (saves quota)")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.logging.level,
                  resolve_path(settings.logging.file))
    cfg = load_eval_config()
    recall_k = int(cfg.get("metrics", {}).get("recall_k", 5))
    judge_enabled = bool(cfg.get("judge", {}).get("enabled", True)) \
        and not args.no_judge

    questions = load_questions(settings.paths.test_questions)
    if args.limit:
        questions = questions[: args.limit]
    questions_by_id = {q.id: q for q in questions}

    versions = [v.strip().lower() for v in args.versions.split(",") if v.strip()]
    for version in versions:
        if version not in ("v1", "v2", "v3"):
            print(f"Unknown version '{version}' - use v1, v2, v3.")
            return 2

    llm: BaseLLM = make_llm(settings)
    is_null_llm = isinstance(llm, NullLLM)
    if is_null_llm:
        print("NOTE: no LLM API key found - V1 answers, routing and the "
              "judge need a key. V2/V3 will run in retrieval-only mode.")

    run_id, run_dir = create_run(settings.paths.results_dir, args.run_id)
    store = ResultStore(run_dir)
    print(f"Evaluation run id: {run_id}  (resume with --run-id {run_id})")

    retriever = None
    workflow = None
    if any(v in ("v2", "v3") for v in versions):
        retriever = _build_retriever(settings)
        if retriever is None:
            print("ERROR: build the vector index first:\n"
                  "    python scripts/build_index.py")
            return 1
        workflow = AskAgentWorkflow(settings, llm, retriever)

    started = time.strftime("%Y-%m-%d %H:%M:%S")

    # ---------------- answer generation pass ----------------------
    for version in versions:
        if version == "v1":
            for question in questions:
                if store.has("v1", question.id):
                    continue
                record = run_v1(question, None if is_null_llm else llm)
                store.save(record)
                print(f"  [v1] answered {question.id}")
        else:
            run_agent_version(version, questions, workflow, store, settings)

    # ---------------- judge pass -----------------------------------
    judge_model = "skipped"
    if judge_enabled and not is_null_llm:
        judge = Judge(llm)
        judge_model = llm.model_name
        print("Scoring answers with the LLM judge (correctness + faithfulness)...")
        _judge_pass(versions, store, judge, questions_by_id, retriever, settings)
    else:
        print("Judge scoring skipped (disabled or no LLM key).")

    # ---------------- summaries ------------------------------------
    extra_markers = cfg.get("refusal_markers", []) or []
    summaries = {}
    for version in versions:
        summaries[version] = summarize_version(
            store.records_for(version), questions_by_id,
            recall_k=recall_k, extra_refusal_markers=extra_markers,
            supports_retrieval=version != "v1",
            supports_tools=version != "v1",
        )

    summary = {
        "run_id": run_id,
        "started_at": started,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "judge_model": judge_model,
        "judge_enabled": judge_enabled,
        "recall_k": recall_k,
        "llm_provider": settings.llm.provider,
        "embedding_backend": settings.embedding.backend,
        "versions": summaries,
        "api_errors_logged": store.error_count(),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                            encoding="utf-8")

    # comparison CSV
    csv_path = run_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric"] + versions)
        for metric in ("questions_answered", "correctness_mean",
                       "faithfulness_mean", "recall_at_5", "tool_accuracy",
                       "refusal_accuracy"):
            writer.writerow([metric] + [summaries[v].get(metric) for v in versions])

    # markdown table for the report
    table = comparison_table(summaries)
    reports_dir = resolve_path(settings.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "results_table.md").write_text(
        "# Evaluation results\n\nRun: " + run_id + "\n\n" + table + "\n",
        encoding="utf-8",
    )
    failure_path = _write_failure_cases(store, questions_by_id,
                                        int(cfg.get("failure_cases", 3)))

    print("\n================ RESULTS ================")
    print(table)
    print(f"\nSummary:     {summary_path}")
    print(f"Comparison:  {csv_path}")
    print(f"Table (md):  {reports_dir / 'results_table.md'}")
    if failure_path:
        print(f"Failures:    {failure_path}")
    print("Charts:      python scripts/generate_reports.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
