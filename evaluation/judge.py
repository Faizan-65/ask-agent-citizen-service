"""LLM judge for correctness and faithfulness (assignment Part D).

Scores every answer on a 1-5 rubric with temperature 0 for consistency.
Raw judge responses are stored in the experiment records so the judge can
be validated manually on 10 questions (scripts/validate_judge.py), as the
assignment requires.

Judge failures (quota, downtime) never crash a run: the record simply
keeps no score and the summary reports how many answers were judged.
"""
from __future__ import annotations

from typing import List, Optional

from src.citations import format_context
from src.llm_client import BaseLLM, LLMError, extract_json
from src.logging_config import get_logger
from src.prompts import (
    JUDGE_CORRECTNESS_SYSTEM,
    JUDGE_FAITHFULNESS_SYSTEM,
    judge_correctness_prompt,
    judge_faithfulness_prompt,
)
from src.schemas import Chunk, JudgeScore

logger = get_logger("judge")


class Judge:
    def __init__(self, llm: Optional[BaseLLM]):
        self.llm = llm
        self.model = llm.model_name if llm is not None else "none"

    @staticmethod
    def _clamp(value) -> int:
        try:
            score = int(round(float(value)))
        except (TypeError, ValueError):
            return 0  # signals "not judgeable"
        return max(1, min(5, score))

    def _score(self, prompt: str, system: str, metric: str,
               temperature: float = 0.0) -> JudgeScore:
        if self.llm is None:
            return JudgeScore(metric=metric, score=0,
                              justification="no LLM configured",
                              parse_error=True)
        try:
            raw = self.llm.generate(prompt, system=system,
                                    temperature=temperature,
                                    max_output_tokens=250)
        except LLMError as exc:
            logger.warning("Judge call failed (%s/%s): %s", metric, self.model, exc)
            return JudgeScore(metric=metric, score=0, justification=str(exc),
                              judge_model=self.model, parse_error=True)
        data = extract_json(raw)
        if not isinstance(data, dict) or "score" not in data:
            return JudgeScore(metric=metric, score=0, justification=raw[:200],
                              judge_model=self.model, raw_response=raw,
                              parse_error=True)
        return JudgeScore(
            metric=metric,
            score=self._clamp(data.get("score")),
            justification=str(data.get("justification", "")),
            judge_model=self.model,
            raw_response=raw,
            parse_error=False,
        )

    def score_correctness(self, question: str, reference_answer: str,
                          answer: str) -> JudgeScore:
        return self._score(
            judge_correctness_prompt(question, reference_answer, answer),
            JUDGE_CORRECTNESS_SYSTEM, "correctness",
        )

    def score_faithfulness(self, answer: str, chunks: List[Chunk]) -> JudgeScore:
        return self._score(
            judge_faithfulness_prompt(answer, format_context(chunks)),
            JUDGE_FAITHFULNESS_SYSTEM, "faithfulness",
        )
