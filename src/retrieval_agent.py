"""Retrieval Agent (assignment Part B, agent 2).

Rewrites the question into a search query (LLM when available, the raw
question otherwise) and retrieves the top-k chunks with full metadata.
On verifier retries the refined query from the verifier is used instead.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from src.config import Settings
from src.llm_client import BaseLLM, LLMError
from src.logging_config import get_logger
from src.prompts import query_rewrite_prompt
from src.retrieval import Retriever
from src.schemas import Chunk

logger = get_logger("retrieval_agent")


@dataclass
class RetrievalOutcome:
    query_used: str
    rewritten: bool
    chunks: List[Chunk] = field(default_factory=list)
    rewrite_source: str = "none"  # llm | fallback | verifier_hint | none


def rewrite_query(
    question: str, llm: Optional[BaseLLM]
) -> Tuple[str, bool, str]:
    """Return (query, rewritten, source). Never raises."""
    if llm is None:
        return question, False, "fallback"
    try:
        raw = llm.generate(
            query_rewrite_prompt(question), temperature=0.0, max_output_tokens=80
        )
        query = raw.strip().strip('"').splitlines()[0].strip()
        if query and len(query.split()) >= 2:
            return query, True, "llm"
        return question, False, "fallback"
    except LLMError as exc:
        logger.info("Query rewrite unavailable (%s); using raw question.", exc)
        return question, False, "fallback"


def retrieve_for_question(
    question: str,
    retriever: Retriever,
    llm: Optional[BaseLLM],
    settings: Settings,
    retry_hint: Optional[str] = None,
    do_rewrite: bool = True,
) -> RetrievalOutcome:
    """Rewrite (optional) then retrieve. Used by the graph and by tests."""
    if retry_hint:
        return RetrievalOutcome(
            query_used=retry_hint, rewritten=True,
            chunks=retriever.retrieve(retry_hint), rewrite_source="verifier_hint",
        )
    if do_rewrite:
        query, rewritten, source = rewrite_query(question, llm)
    else:
        query, rewritten, source = question, False, "none"
    chunks = retriever.retrieve(query)
    logger.debug("Retrieval: %d chunks for query '%s'", len(chunks), query)
    return RetrievalOutcome(
        query_used=query, rewritten=rewritten, chunks=chunks, rewrite_source=source
    )
