"""Tool Agent (assignment Part B, agent 3).

Calls the two Track-3 tools with arguments taken from the question.
Argument extraction is deterministic (regex rules) with an optional LLM
structured-extraction pass; the actual calculations live in src/tools.py
and never involve the LLM.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

from src.config import Settings
from src.llm_client import BaseLLM, LLMError, extract_json
from src.logging_config import get_logger
from src.prompts import TOOL_EXTRACTION_PROMPT
from src.schemas import RoutingDecision, ToolResult
from src.tools import (
    FeeCalculator,
    ProcessingDateCalculator,
    detect_service,
    extract_counting,
    extract_passport_attributes,
    extract_processing_type,
    extract_service_type,
    extract_user_days,
    extract_vehicle_category,
    parse_date,
)

logger = get_logger("tool_agent")


def _llm_extract_arguments(
    question: str, llm: Optional[BaseLLM]
) -> Optional[Dict[str, Any]]:
    """Ask the LLM for structured tool arguments. Returns None on failure."""
    if llm is None:
        return None
    try:
        raw = llm.generate(
            TOOL_EXTRACTION_PROMPT.replace("{question}", question),
            temperature=0.0,
            max_output_tokens=300,
        )
        data = extract_json(raw)
        return data if isinstance(data, dict) else None
    except (LLMError, Exception):  # noqa: BLE001 - any failure -> rules
        logger.info("LLM tool-argument extraction failed; using rules.")
        return None


def build_tool_spec(
    question: str, llm: Optional[BaseLLM] = None
) -> Dict[str, Any]:
    """Merge deterministic extraction with (optional) LLM extraction."""
    spec: Dict[str, Any] = {
        "service": detect_service(question),
        "processing_type": extract_processing_type(question),
        "pages": extract_passport_attributes(question).get("pages"),
        "validity_years": extract_passport_attributes(question).get("validity_years"),
        "vehicle_category": extract_vehicle_category(question),
        "service_type": extract_service_type(question),
        "start_date": parse_date(question),
        "user_days": extract_user_days(question),
        "counting": extract_counting(question),
        "wants_fee": False,
        "wants_date": False,
    }
    low = question.lower()
    fee_words = ("fee", "fees", "cost", "price", "how much", "charge")
    date_words = (
        "how long", "when will", "when can", "how many days",
        "how many working days", "processing time", "ready by", "by when",
        "expected date", "take to",
    )
    spec["wants_fee"] = any(w in low for w in fee_words)
    spec["wants_date"] = any(w in low for w in date_words)

    # LLM pass may refine (only trusted for known enum values)
    llm_data = _llm_extract_arguments(question, llm)
    if llm_data:
        for key in ("service", "processing_type", "vehicle_category", "service_type"):
            if isinstance(llm_data.get(key), str) and llm_data[key]:
                spec[key] = llm_data[key]
        for key in ("pages", "validity_years", "user_days"):
            value = llm_data.get(key)
            if isinstance(value, int) and value > 0:
                spec[key] = value
        if isinstance(llm_data.get("start_date"), str):
            parsed = parse_date(llm_data["start_date"])
            if parsed:
                spec["start_date"] = parsed
        if llm_data.get("counting") in ("working_days", "calendar_days"):
            spec["counting"] = llm_data["counting"]
        tools_needed = llm_data.get("tools_needed")
        if isinstance(tools_needed, list):
            if "fee_calculator" in tools_needed:
                spec["wants_fee"] = True
            if "processing_date_calculator" in tools_needed:
                spec["wants_date"] = True
    return spec


def run_tools(
    question: str,
    routing: RoutingDecision,
    settings: Settings,
    llm: Optional[BaseLLM] = None,
) -> List[ToolResult]:
    """Execute every tool the question needs. Returns [] if routing said no."""
    if not routing.needs_tool:
        return []
    spec = build_tool_spec(question, llm)

    wants_fee = routing.tool_name == "fee_calculator" or spec["wants_fee"]
    wants_date = (
        routing.tool_name == "processing_date_calculator" or spec["wants_date"]
    )
    service = spec.get("service") or "passport"
    results: List[ToolResult] = []

    if wants_fee:
        fee_calc = FeeCalculator(settings)
        category = spec.get("service") or "passport"
        if category == "nadra" and not spec.get("service_type"):
            spec["service_type"] = "new"
        attributes: Dict[str, Any] = {}
        if category == "passport":
            if spec.get("pages"):
                attributes["pages"] = spec["pages"]
            if spec.get("validity_years"):
                attributes["validity_years"] = spec["validity_years"]
        elif category == "driving_licence":
            if spec.get("service_type"):
                attributes["service_type"] = spec["service_type"]
            if spec.get("vehicle_category"):
                attributes["vehicle_category"] = spec["vehicle_category"]
        elif category in ("nadra", "fbr"):
            if spec.get("service_type"):
                attributes["service_type"] = spec["service_type"]
        results.append(
            fee_calc.calculate(
                category=category,
                attributes=attributes or None,
                processing_type=spec.get("processing_type"),
            )
        )

    if wants_date:
        date_calc = ProcessingDateCalculator(settings)
        start: date = spec.get("start_date") or date.today()
        results.append(
            date_calc.estimate(
                service=service,
                start_date=start,
                processing_type=spec.get("processing_type"),
                user_days=spec.get("user_days"),
                counting=spec.get("counting"),
            )
        )

    logger.info("Tool agent executed %d tool(s).", len(results))
    return results
