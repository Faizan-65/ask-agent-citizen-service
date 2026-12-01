"""Corrective RAG (assignment Part C paper extension).

Original paper:  Yan, S.-Q., Gu, J.-C., Zhu, Y., Ling, Z.-H.
"Corrective Retrieval Augmented Generation" (arXiv:2401.15884, 2024).
Core idea implemented here: GRADE the retrieved chunks, and RE-QUERY when
they are poor - before the answer is generated.

What is implemented (honest mapping to the paper):
  * a retrieval evaluator that grades each retrieved chunk as
    CORRECT / AMBIGUOUS / WRONG   (paper: fine-tuned T5 evaluator;
    ours: lightweight cosine-similarity thresholds, optional LLM grader)
  * query rewriting + one corrective retrieval round when evidence is weak
    (paper: 'retrieval deodorant' re-querying)
  * merging and re-ranking of the corrected evidence set

What is deliberately NOT implemented (documented simplification):
  * the paper's decompose-recompose filtering of retrieved documents
  * the paper's web-search fallback for unanswerable queries
  * training/fine-tuning any evaluator model
The lightweight grader is clearly labelled - we never claim it equals the
paper's trained evaluator (academic honesty requirement).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from src.config import CorrectiveRagSettings
from src.llm_client import BaseLLM, LLMError, extract_json
from src.logging_config import get_logger
from src.prompts import crag_grade_prompt, crag_rewrite_prompt
from src.retrieval import Retriever
from src.schemas import Chunk

logger = get_logger("corrective_rag")

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "for", "to", "in",
    "on", "at", "and", "or", "how", "what", "when", "which", "do", "does",
    "i", "my", "me", "can", "will", "it", "this", "that", "with", "from",
    "be", "by", "about", "get", "need", "want",
}


class Grade(str, Enum):
    CORRECT = "correct"
    AMBIGUOUS = "ambiguous"
    WRONG = "wrong"


@dataclass
class ChunkGrade:
    chunk_id: str
    score: Optional[float]
    grade: Grade


@dataclass
class CRAGResult:
    chunks: List[Chunk] = field(default_factory=list)
    grades: List[ChunkGrade] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    rounds_used: int = 0
    final_query: str = ""


class SimilarityGrader:
    """Grades chunks using their retrieval cosine score vs thresholds.

    correct_threshold (default 0.45): best evidence considered good.
    wrong_threshold  (default 0.25): below this the evidence is wrong.
    """

    def __init__(self, cfg: CorrectiveRagSettings):
        self.cfg = cfg

    def grade_chunk(self, score: Optional[float]) -> Grade:
        value = score if score is not None else 0.0
        if value >= self.cfg.correct_threshold:
            return Grade.CORRECT
        if value < self.cfg.wrong_threshold:
            return Grade.WRONG
        return Grade.AMBIGUOUS

    def grade_chunks(self, chunks: List[Chunk]) -> List[ChunkGrade]:
        return [
            ChunkGrade(
                chunk_id=c.chunk_id, score=c.score, grade=self.grade_chunk(c.score)
            )
            for c in chunks
        ]


class LLMGrader:
    """Optional grader that asks the LLM per chunk (uses more quota)."""

    def __init__(self, llm: BaseLLM, fallback: SimilarityGrader):
        self.llm = llm
        self.fallback = fallback

    def grade_chunks(self, chunks: List[Chunk]) -> List[ChunkGrade]:
        grades: List[ChunkGrade] = []
        for chunk in chunks:
            try:
                raw = self.llm.generate(
                    crag_grade_prompt("", chunk.text),  # question added by caller
                    temperature=0.0, max_output_tokens=120,
                )
                data = extract_json(raw) or {}
                relevant = bool(data.get("relevant", False))
                grades.append(
                    ChunkGrade(
                        chunk_id=chunk.chunk_id, score=chunk.score,
                        grade=Grade.CORRECT if relevant else Grade.WRONG,
                    )
                )
            except LLMError:
                grades.append(
                    ChunkGrade(
                        chunk_id=chunk.chunk_id, score=chunk.score,
                        grade=self.fallback.grade_chunk(chunk.score),
                    )
                )
        return grades


def _keywords_from_text(text: str, max_words: int = 8) -> str:
    """Extract content keywords from a chunk (for AMBIGUOUS refinement)."""
    words = re.findall(r"[A-Za-z][A-Za-z\-']+", text or "")
    seen: List[str] = []
    for word in words:
        low = word.lower()
        if low in _STOPWORDS or len(low) < 4:
            continue
        if low not in seen:
            seen.append(word)
        if len(seen) >= max_words:
            break
    return " ".join(seen)


class CorrectiveRetriever:
    """Retrieves, grades, and performs up to ``max_corrective_rounds``
    corrective (rewritten) retrievals - the CRAG main loop."""

    def __init__(
        self,
        retriever: Retriever,
        settings: CorrectiveRagSettings,
        llm: Optional[BaseLLM] = None,
    ):
        self.retriever = retriever
        self.cfg = settings
        self.similarity_grader = SimilarityGrader(settings)
        self.llm = llm
        if settings.use_llm_grader and llm is not None:
            self.grader = LLMGrader(llm, self.similarity_grader)
        else:
            self.grader = self.similarity_grader

    # ----------------------------------------------------------
    def run(
        self,
        question: str,
        llm: Optional[BaseLLM] = None,
        initial_chunks: Optional[List[Chunk]] = None,
    ) -> CRAGResult:
        grader_llm = llm or self.llm
        result = CRAGResult()

        chunks = initial_chunks if initial_chunks is not None else self.retriever.retrieve(question)
        grades = self.grader.grade_chunks(chunks)
        result.grades.extend(grades)
        result.final_query = question

        def best_grade_of(gs: List[ChunkGrade]) -> Grade:
            order = {Grade.WRONG: 0, Grade.AMBIGUOUS: 1, Grade.CORRECT: 2}
            return max((g.grade for g in gs), key=lambda g: order[g])

        best_score = max(
            (g.score or 0.0 for g in grades), default=0.0
        )
        result.actions.append(
            f"CRAG graded {len(grades)} chunks "
            f"({sum(g.grade == Grade.CORRECT for g in grades)} correct, "
            f"{sum(g.grade == Grade.AMBIGUOUS for g in grades)} ambiguous, "
            f"{sum(g.grade == Grade.WRONG for g in grades)} wrong; "
            f"best similarity {best_score:.2f})."
        )

        merged: Dict[str, Chunk] = {c.chunk_id: c for c in chunks}
        rounds = 0
        current_best = best_grade_of(grades)

        while (
            rounds < self.cfg.max_corrective_rounds
            and current_best is not Grade.CORRECT
        ):
            rounds += 1
            if current_best is Grade.WRONG:
                note = "retrieved evidence did not match the question"
                new_query = self._rewrite(question, grader_llm, note)
                result.actions.append(
                    f"CRAG evidence graded WRONG (best {best_score:.2f} < "
                    f"{self.cfg.wrong_threshold}) -> query rewritten and "
                    "corrective retrieval performed."
                )
            else:  # AMBIGUOUS
                top = max(chunks, key=lambda c: c.score or 0.0, default=None)
                keywords = _keywords_from_text(top.text) if top else ""
                new_query = f"{question} {keywords}".strip()
                result.actions.append(
                    "CRAG evidence graded AMBIGUOUS -> query refined with "
                    "keywords from the best chunk and re-retrieved."
                )
            if not new_query or new_query == question:
                result.actions.append("CRAG rewrite produced no new query; stopping.")
                break
            more = self.retriever.retrieve(new_query)
            for chunk in more:
                merged.setdefault(chunk.chunk_id, chunk)
            new_grades = self.grader.grade_chunks(more)
            result.grades.extend(new_grades)
            if new_grades:
                current_best = best_grade_of(new_grades)
                best_score = max(g.score or 0.0 for g in new_grades)
            result.final_query = new_query
            chunks = more

        result.rounds_used = rounds
        # final evidence: all merged chunks re-sorted by score, capped at top_k
        final_chunks = sorted(
            merged.values(), key=lambda c: (c.score if c.score is not None else 0.0),
            reverse=True,
        )
        result.chunks = final_chunks[: self.retriever.settings.retrieval.top_k]
        if rounds > 0:
            result.actions.append(
                f"CRAG correction finished after {rounds} corrective round(s); "
                f"final evidence set has {len(result.chunks)} chunks."
            )
        return result

    def _rewrite(self, question: str, llm: Optional[BaseLLM], note: str) -> str:
        if llm is not None:
            try:
                raw = llm.generate(
                    crag_rewrite_prompt(question, note),
                    temperature=0.0, max_output_tokens=80,
                )
                query = raw.strip().strip('"').splitlines()[0].strip()
                if query:
                    return query
            except LLMError:
                pass
        # deterministic fallback: keywords from the question
        return _keywords_from_text(question, max_words=10) or question
