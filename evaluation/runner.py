"""V2/V3 runner: executes the AskAgent workflow per test question.

Every completed question is saved to the ResultStore immediately
(resume-safe): interrupting the run and restarting with the same --run-id
skips all questions that already have records.
"""
from __future__ import annotations

import time
from typing import Dict, List

from src.config import Settings
from src.graph import AskAgentWorkflow
from src.logging_config import get_logger
from src.schemas import FinalResult, TestQuestion

logger = get_logger("runner")


def record_from_final(final: FinalResult, question: TestQuestion) -> Dict:
    """Flatten a FinalResult into a JSON experiment record."""
    return {
        "question_id": question.id,
        "version": final.version,
        "question": final.question,
        "answer": final.answer,
        "extractive_only": final.extractive_only,
        "refusal_flag": final.refusal,
        "retrieved_doc_ids": [s.get("document_id") for s in final.sources],
        "retrieved_titles": [s.get("title") for s in final.sources],
        "retrieved_scores": [
            s.get("score") for s in final.sources if s.get("score") is not None
        ],
        "tool_results": [
            {
                "tool_name": tr.tool_name,
                "status": tr.status,
                "arguments": tr.arguments,
                "result": tr.result,
                "human_readable": tr.human_readable,
            }
            for tr in final.tool_results
        ],
        "queries_used": final.queries_used,
        "crag_actions": final.crag_actions,
        "retries_used": final.retries_used,
        "verification_supported": final.verification_supported,
        "routing": final.routing.model_dump() if final.routing else None,
        "errors": final.errors,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def run_agent_version(
    version: str,
    questions: List[TestQuestion],
    workflow: AskAgentWorkflow,
    store,
    settings: Settings,
) -> int:
    """Run all questions for one version. Returns number of NEW records."""
    done = 0
    skipped = 0
    for question in questions:
        if store.has(version, question.id):
            skipped += 1
            continue
        logger.info("[%s] Q%s: %s", version, question.id, question.question[:60])
        final = workflow.ask(question.question, version=version)
        record = record_from_final(final, question)
        store.save(record)
        done += 1
    logger.info("[%s] finished: %d new, %d skipped (resume)",
                version, done, skipped)
    return done
