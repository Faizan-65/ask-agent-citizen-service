"""Answer + Verifier Agent (assignment Part B, agent 4).

Writes the final cited answer from the retrieved sources (plus tool
results), then checks that the answer is actually supported by those
sources. If verification fails, the LangGraph workflow sends the question
back for another search (at most 2 retries, enforced in src/graph.py).

When no LLM is configured the agent degrades to an honest 'extractive'
mode: it shows the retrieved official excerpts instead of pretending.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from src.citations import (
    build_source_list,
    format_context,
    looks_like_refusal,
    validate_citations,
)
from src.config import Settings
from src.llm_client import BaseLLM, LLMError, extract_json
from src.logging_config import get_logger
from src.prompts import (
    ANSWER_SYSTEM,
    VERIFIER_SYSTEM,
    answer_prompt,
    tool_result_block,
    verifier_prompt,
)
from src.schemas import Chunk, ToolResult, VerifierDecision

logger = get_logger("answer_agent")

_NO_EVIDENCE_ANSWER = (
    "I could not find the answer to your question in the collected official "
    "documents. The information is not contained in my current corpus, so I "
    "cannot answer honestly. Please check the official website of the "
    "relevant authority (DGI&P for passports, NADRA for CNIC, DLIMS for "
    "Punjab driving licences, FBR for tax registration), or ask me about "
    "one of these services."
)

_OFF_TOPIC_ANSWER = (
    "I am the Pakistan Citizen Services Assistant. I can answer questions "
    "about passports, NADRA CNIC cards, Punjab driving licences and FBR tax "
    "registration - please ask me about one of those services."
)


def _extractive_answer(
    chunks: List[Chunk], tool_results: List[ToolResult]
) -> str:
    """Honest fallback when no LLM is available: show the real excerpts."""
    lines: List[str] = []
    if tool_results:
        for tr in tool_results:
            if tr.status in ("ok", "unavailable"):
                lines.append(f"{tr.human_readable}")
                for note in tr.notes:
                    lines.append(f"- note: {note}")
    if chunks:
        if lines:
            lines.append("")
        lines.append("The retrieved official sources say:")
        for number, chunk in enumerate(chunks[:3], start=1):
            excerpt = chunk.text.strip().replace("\n", " ")
            if len(excerpt) > 350:
                excerpt = excerpt[:350] + "..."
            lines.append(
                f"[{number}] {chunk.document_title} "
                f"({chunk.source_name}):\n{excerpt}"
            )
    if not lines:
        return _NO_EVIDENCE_ANSWER
    header = (
        "(Retrieval-only mode: no LLM API key is configured, so I am "
        "showing the retrieved official text instead of a written answer.)\n\n"
    )
    return header + "\n".join(lines)


def generate_answer(
    question: str,
    chunks: List[Chunk],
    tool_results: List[ToolResult],
    llm: Optional[BaseLLM],
    settings: Optional[Settings] = None,
    attempt_note: str = "",
) -> Tuple[str, bool]:
    """Returns (answer_text, extractive_only). Never raises."""
    if not chunks and not tool_results:
        return _OFF_TOPIC_ANSWER if attempt_note == "no_routing" else _NO_EVIDENCE_ANSWER, True

    if llm is None:
        return _extractive_answer(chunks, tool_results), True

    tool_block = tool_result_block(tool_results)
    try:
        answer = llm.generate(
            answer_prompt(question, format_context(chunks), tool_block, attempt_note),
            system=ANSWER_SYSTEM,
        )
        if answer.strip():
            return answer.strip(), False
    except LLMError as exc:
        logger.warning("Answer generation failed (%s); using extractive mode.", exc)
    return _extractive_answer(chunks, tool_results), True


def verify_answer(
    question: str,
    answer: str,
    chunks: List[Chunk],
    tool_results: List[ToolResult],
    llm: Optional[BaseLLM],
    settings: Optional[Settings] = None,
) -> VerifierDecision:
    """Check the answer against the sources. LLM judge + deterministic checks.

    This verifies the ANSWER (Part B responsibility). The CRAG grader in
    src/corrective_rag.py separately verifies RETRIEVAL QUALITY (Part C).
    The two responsibilities stay independent, as required.
    """
    n_sources = len(chunks)
    issues = validate_citations(answer, n_sources)

    # deterministic tool check: ok tool results must appear in the answer
    for tr in tool_results:
        if tr.status == "ok" and tr.result:
            fee = tr.result.get("fee_pkr")
            if isinstance(fee, (int, float)) and fee > 0:
                fee_str = f"{int(fee):,}"
                if fee_str not in answer and str(int(fee)) not in answer.replace(",", ""):
                    issues.append(
                        f"The calculated fee Rs {fee_str} from the "
                        "fee_calculator does not appear in the answer."
                    )
            official = tr.result.get("expected_date_display")
            if official and official not in answer:
                issues.append(
                    f"The calculated expected date '{official}' does not "
                    "appear in the answer."
                )

    if looks_like_refusal(answer):
        # refusals have nothing to verify - they are supported by design
        return VerifierDecision(
            supported=True, issues=[], retry_hint=None, checked_by="heuristic"
        )

    if llm is not None:
        try:
            raw = llm.generate(
                verifier_prompt(
                    question, answer, format_context(chunks),
                    tool_result_block(tool_results),
                ),
                system=VERIFIER_SYSTEM,
                temperature=0.0,
                max_output_tokens=400,
            )
            data = extract_json(raw)
            if isinstance(data, dict):
                llm_supported = bool(data.get("supported", False))
                llm_issues = [str(i) for i in data.get("issues", []) if i]
                hint = data.get("retry_hint")
                combined = sorted(set(issues + llm_issues))
                return VerifierDecision(
                    supported=llm_supported and not combined,
                    issues=combined,
                    retry_hint=(hint or None) if not llm_supported else None,
                    checked_by="llm",
                )
        except LLMError as exc:
            logger.info("Verifier LLM unavailable (%s); heuristic only.", exc)

    # heuristic-only decision
    supported = not issues
    retry_hint = None
    if not supported and chunks:
        best = max(chunks, key=lambda c: c.score or 0.0, default=None)
        retry_hint = (
            f"search for: {question} official requirements fee processing"
            + (f" {best.document_title}" if best else "")
        )
    return VerifierDecision(
        supported=supported, issues=issues, retry_hint=retry_hint,
        checked_by="heuristic",
    )
