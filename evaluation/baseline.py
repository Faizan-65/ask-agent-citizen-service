"""V1 baseline: the LLM alone (no project documents, no tools).

Isolates the value added by the RAG pipeline and the agents. The prompt is
deliberately plain so the comparison is fair: same model, same temperature
as V2/V3 (settings.llm.temperature).
"""
from __future__ import annotations

import time
from typing import Dict, Optional

from src.citations import looks_like_refusal
from src.llm_client import BaseLLM, LLMError
from src.logging_config import get_logger
from src.schemas import TestQuestion

logger = get_logger("baseline")

V1_SYSTEM = (
    "You answer questions from general knowledge. Answer briefly in simple "
    "English. If you are not sure about current official rules or fees, say "
    "so honestly."
)


def run_v1(question: TestQuestion, llm: Optional[BaseLLM]) -> Dict:
    """Answer one question with the plain LLM. Returns an experiment record."""
    if llm is None:
        return {
            "question_id": question.id,
            "version": "v1",
            "question": question.question,
            "answer": ("(V1 skipped: no LLM API key configured - the baseline "
                       "needs a working LLM.)"),
            "extractive_only": True,
            "refusal_flag": False,
            "retrieved_doc_ids": [],
            "retrieved_titles": [],
            "retrieved_scores": [],
            "tool_results": [],
            "queries_used": [],
            "retries_used": 0,
            "errors": ["no_llm"],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    try:
        answer = llm.generate(
            f"Question about Pakistani government services:\n{question.question}",
            system=V1_SYSTEM,
        ).strip()
    except LLMError as exc:
        logger.warning("V1 generation failed for %s: %s", question.id, exc)
        answer = f"(V1 generation failed: {exc})"
    return {
        "question_id": question.id,
        "version": "v1",
        "question": question.question,
        "answer": answer,
        "extractive_only": False,
        "refusal_flag": looks_like_refusal(answer),
        "retrieved_doc_ids": [],   # V1 performs no retrieval
        "retrieved_titles": [],
        "retrieved_scores": [],
        "tool_results": [],        # V1 has no tools
        "queries_used": [],
        "retries_used": 0,
        "errors": [],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
