"""Router Agent (assignment Part B, agent 1).

Decides what a question needs: documents, a tool, both, or out of scope.
Primary path: LLM with a strict JSON contract. Fallback path: transparent
keyword rules (so the system also works offline / without API quota).
"""
from __future__ import annotations

import re
from typing import Optional

from src.config import Settings
from src.llm_client import BaseLLM, LLMError, extract_json
from src.logging_config import get_logger
from src.prompts import ROUTER_SYSTEM, router_prompt
from src.schemas import RoutingDecision
from src.tools import detect_service

logger = get_logger("router")

# ------------------------------------------------------------------
# Keyword fallback rules (documented, deterministic, testable)
# ------------------------------------------------------------------
OUT_OF_SCOPE_PATTERNS = [
    r"\bweather\b", r"\bjoke\b", r"\bpoem\b", r"\brecipe\b", r"\bcook\b",
    r"\bcricket\b|\bfootball\b|\bmatch score\b", r"\bstock (price|market)\b",
    r"\bmovie\b|\bsong\b", r"\bhomework\b", r"\bcode\b.*\bpython\b",
    r"\bvisa\b.*\b(canada|usa|uk|europe|australia|schengen|japan|china)\b",
    r"\buniversity admission\b|\bsemester enrollment\b|\bcgpa\b|\bgpa\b",
    r"\bvisa requirement", r"\bembassy\b", r"\bhotel\b|\bflight\b",
]
FEE_PATTERNS = [
    r"\bfee\b", r"\bfees\b", r"\bcost\b", r"\bprice\b", r"\bhow much\b",
    r"\bcharge", r"\bexpensive\b", r"\brs\.?\s*\d", r"\brupees?\b",
]
DATE_PATTERNS = [
    r"\bhow long\b", r"\bwhen will\b", r"\bwhen can\b", r"\bwhen (do|does)\b",
    r"\bhow many days\b", r"\bhow many working days\b", r"\bprocessing time\b",
    r"\bready by\b", r"\bby when\b", r"\bhow soon\b", r"\btake to (process|issue|get)\b",
    r"\bexpected date\b", r"\bwhat date\b.*\b(receive|get|collect)\b",
]


def _matches_any(text: str, patterns) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in patterns)


def keyword_route(question: str) -> RoutingDecision:
    """Deterministic routing used when no LLM is available (and in tests)."""
    low = (question or "").lower()
    service = detect_service(question)
    out_of_scope = False
    if _matches_any(low, OUT_OF_SCOPE_PATTERNS) and not service:
        out_of_scope = True
    needs_fee = _matches_any(low, FEE_PATTERNS)
    needs_date = _matches_any(low, DATE_PATTERNS)
    tool_name = None
    if needs_fee:
        tool_name = "fee_calculator"
    elif needs_date:
        tool_name = "processing_date_calculator"
    # A question about 'how much does it cost AND when will it be ready'
    # needs both tools; the Tool Agent detects that from the question text.
    needs_tool = needs_fee or needs_date
    needs_documents = not out_of_scope
    reason = (
        "Out of scope: no government service detected and an unrelated topic "
        "matched."
        if out_of_scope
        else f"Keyword routing: service={service}, tool={tool_name or 'none'}."
    )
    return RoutingDecision(
        needs_documents=needs_documents,
        needs_tool=needs_tool,
        tool_name=tool_name,
        out_of_scope=out_of_scope,
        service=service,
        reason=reason,
        decided_by="keyword",
    )


def route(
    question: str,
    llm: Optional[BaseLLM],
    settings: Optional[Settings] = None,
) -> RoutingDecision:
    """Route with the LLM when possible, otherwise with keyword rules."""
    if llm is None:
        return keyword_route(question)
    try:
        raw = llm.generate(
            router_prompt(question),
            system=ROUTER_SYSTEM,
            temperature=0.0,
            max_output_tokens=250,
        )
        data = extract_json(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Router returned non-JSON output: {raw[:120]}")
        decision = RoutingDecision.model_validate(
            {
                "needs_documents": bool(data.get("needs_documents", False)),
                "needs_tool": bool(data.get("needs_tool", False)),
                "tool_name": data.get("tool_name"),
                "out_of_scope": bool(data.get("out_of_scope", False)),
                "service": data.get("service"),
                "reason": data.get("reason", ""),
                "decided_by": "llm",
            }
        )
        return decision
    except LLMError as exc:
        logger.info("Router LLM unavailable (%s); using keyword fallback.", exc)
        return keyword_route(question)
    except Exception as exc:  # malformed JSON etc.
        logger.info("Router output invalid (%s); using keyword fallback.", exc)
        return keyword_route(question)
