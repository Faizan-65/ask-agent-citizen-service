"""Deterministic tools (assignment Track 3):

* Tool A - Government Fee Calculator  (official fee tables JSON)
* Tool B - Processing-Date Calculator (published durations + working days)

The LLM NEVER invents numbers. It may only help extract the arguments
(service, category, dates) from the question; the arithmetic is pure
Python. When a fee or duration is not in the verified tables, the tool
returns status='unavailable' with a clear explanation - it never guesses.

Both tools distinguish:
  * calendar days vs working days (Sat/Sun weekend in Pakistan)
  * officially published durations vs user-provided estimates
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import Settings, resolve_path
from src.logging_config import get_logger
from src.schemas import ToolResult

logger = get_logger("tools")

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
}


# ---------------------------------------------------------------
# Argument extraction helpers (deterministic, no LLM needed)
# ---------------------------------------------------------------
def parse_date(text: str) -> Optional[date]:
    """Parse common date formats found in citizen questions."""
    if not text:
        return None
    low = text.lower().strip()
    if low in ("today", "now"):
        return date.today()
    iso = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if iso:
        try:
            return date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
        except ValueError:
            return None
    slash = re.search(r"(\d{1,2})[/.](\d{1,2})[/.](\d{4})", text)
    if slash:
        d, m, y = int(slash.group(1)), int(slash.group(2)), int(slash.group(3))
        try:
            return date(y, m, d)  # Pakistani convention: day/month/year
        except ValueError:
            try:
                return date(y, d, m)
            except ValueError:
                return None
    words = re.search(
        r"(\d{1,2})(?:st|nd|rd|th)?\s+(january|february|march|april|may|june|"
        r"july|august|september|october|november|december)\s+(\d{4})",
        low,
    )
    if words:
        try:
            return date(int(words.group(3)), MONTHS[words.group(2)], int(words.group(1)))
        except ValueError:
            return None
    words_rev = re.search(
        r"(january|february|march|april|may|june|july|august|september|"
        r"october|november|december)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})",
        low,
    )
    if words_rev:
        try:
            return date(int(words_rev.group(3)), MONTHS[words_rev.group(1)],
                        int(words_rev.group(2)))
        except ValueError:
            return None
    return None


def extract_processing_type(text: str) -> Optional[str]:
    low = (text or "").lower()
    if re.search(r"\bexecutive\b", low):
        return "executive"
    if re.search(r"\b(urgent|fast[\s-]?track|express)\b", low):
        return "urgent"
    if re.search(r"\bnormal\b|\bregular\b|\bstandard\b", low):
        return "normal"
    return None


def detect_service(text: str) -> Optional[str]:
    low = (text or "").lower()
    if re.search(r"\bpassport\b|\bdgip\b|\be-?passport\b", low):
        return "passport"
    if re.search(r"\bcnic\b|\bnadra\b|\bsmart (id )?card\b|\bb-?form\b|\bcrc\b", low):
        return "nadra"
    if re.search(r"\bdriv(ing|er'?s)?\s*licen[cs]e\b|\bdlims\b|\blearner\b", low):
        return "driving_licence"
    if re.search(r"\bntn\b|\bfbr\b|\btax\b|\biris\b|\bfiler\b", low):
        return "fbr"
    return None


def extract_passport_attributes(text: str) -> Dict[str, int]:
    attrs: Dict[str, int] = {}
    pages = re.search(r"(\d{2})[\s-]*page", (text or "").lower())
    if pages and pages.group(1) in ("36", "72"):
        attrs["pages"] = int(pages.group(1))
    validity = re.search(r"(\d{1,2})[\s-]*year", (text or "").lower())
    if validity and validity.group(1) in ("5", "10"):
        attrs["validity_years"] = int(validity.group(1))
    return attrs


VEHICLE_PATTERNS = [
    (r"\bmotor\s?cycle\b|\bm[\s./-]?cycle\b|\bbike\b", "m_cycle"),
    (r"\bcar\b|\bjeep\b", "car_jeep"),
    (r"\bltv\b|\blight transport\b", "ltv"),
    (r"\brickshaw\b", "rickshaw"),
    (r"\bhtv\b|\bheavy transport\b", "htv"),
]


def extract_vehicle_category(text: str) -> Optional[str]:
    low = (text or "").lower()
    for pattern, category in VEHICLE_PATTERNS:
        if re.search(pattern, low):
            return category
    return None


def extract_service_type(text: str) -> Optional[str]:
    low = (text or "").lower()
    patterns = [
        (r"\blearner\b|\blearning\b", "learner"),
        (r"\brenewal\b|\brenew\b", "renewal"),
        (r"\bduplicate\b|\blost\b|\bmisplaced\b", "duplicate"),
        (r"\binternational\b", "international"),
        (r"\bmodification\b|\bchange (of|my) (name|address|photo)", "modification"),
        (r"\bnew\b|\bfirst time\b|\bfresh\b", "new"),
        (r"\bb-?form\b|\bcrc\b|child", "crc"),
        (r"\bregist(er|ration)\b", "registration"),
    ]
    for pattern, service_type in patterns:
        if re.search(pattern, low):
            return service_type
    return None


def extract_user_days(text: str) -> Optional[int]:
    match = re.search(r"(\d{1,3})\s*(working\s+|calendar\s+)?days?\b", (text or "").lower())
    if match:
        return int(match.group(1))
    return None


def extract_counting(text: str) -> Optional[str]:
    low = (text or "").lower()
    if "working day" in low:
        return "working_days"
    if "calendar day" in low:
        return "calendar_days"
    return None


# ---------------------------------------------------------------
# Tool A: Government Fee Calculator
# ---------------------------------------------------------------
class FeeCalculator:
    """Looks up official fees in config/fee_tables.json (never invents)."""

    def __init__(self, settings: Settings):
        self.path = resolve_path(settings.tools.fee_tables)
        self._data: Dict[str, Any] = {}
        if self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            logger.warning("Fee tables file missing: %s", self.path)

    def calculate(
        self,
        category: str,
        attributes: Optional[Dict[str, Any]] = None,
        processing_type: Optional[str] = None,
    ) -> ToolResult:
        attributes = dict(attributes or {})
        processing_type = processing_type or "normal"
        entries = [
            e for e in self._data.get("fees", [])
            if e.get("category") == category
        ]
        if not entries:
            return ToolResult(
                tool_name="fee_calculator",
                status="unavailable",
                arguments={"category": category, **attributes},
                human_readable=(
                    f"No verified fee table entry exists for category "
                    f"'{category}'. I cannot calculate this fee - please "
                    "check the official website."
                ),
                notes=["Add the fee to config/fee_tables.json with its "
                       "official source (see DATA_COLLECTION_GUIDE.md)."],
            )

        # attributes subset matching (entry attributes must all be provided)
        def matches(entry: Dict[str, Any]) -> bool:
            entry_attrs = entry.get("attributes", {}) or {}
            return all(
                str(attributes.get(k)).lower() == str(v).lower()
                for k, v in entry_attrs.items()
            )

        candidates = [e for e in entries if matches(e)]
        if not candidates:
            return ToolResult(
                tool_name="fee_calculator",
                status="unavailable",
                arguments={"category": category, **attributes},
                human_readable=(
                    f"I found fee tables for '{category}' but none matching "
                    f"the details {attributes}. I cannot calculate this fee "
                    "without guessing - please check the official website."
                ),
                notes=[e.get("service", "") for e in entries][:5],
            )

        entry = candidates[0]
        options = entry.get("options", []) or []
        chosen = next(
            (o for o in options if o.get("processing_type") == processing_type),
            None,
        )
        arguments = {"category": category, **attributes,
                     "processing_type": processing_type}
        source_refs = [entry.get("source_url", "")]
        status_value = entry.get("verification_status", "needs_verification")

        if not options:
            return ToolResult(
                tool_name="fee_calculator",
                status="unavailable",
                arguments=arguments,
                human_readable=(
                    f"The official fee for '{entry.get('service')}' is not "
                    "available in my verified fee table (no reliable "
                    "published figure). Please check the official website: "
                    f"{entry.get('source_url')}"
                ),
                notes=["verification_status: " + status_value],
                source_refs=source_refs,
            )
        if chosen is None:
            available = ", ".join(sorted({o.get("processing_type", "?") for o in options}))
            return ToolResult(
                tool_name="fee_calculator",
                status="unavailable",
                arguments=arguments,
                human_readable=(
                    f"'{processing_type}' processing is not listed for "
                    f"'{entry.get('service')}'. Available options: {available}."
                ),
                source_refs=source_refs,
            )

        fee = chosen.get("fee_pkr")
        fee_text = f"Rs {fee:,}" if isinstance(fee, (int, float)) else "unknown"
        human = (
            f"{entry.get('service')} - {processing_type} processing fee: "
            f"{fee_text}. "
            f"Source: {entry.get('source_name')} ({entry.get('source_url')}), "
            f"{entry.get('effective_date') or 'date not recorded'}."
        )
        notes: List[str] = []
        if chosen.get("note"):
            notes.append(chosen["note"])
        if status_value != "verified_official_site":
            notes.append(
                "This fee is marked '" + status_value + "' - verify on the "
                "official website before relying on it."
            )
        breakdown = chosen.get("breakdown")
        return ToolResult(
            tool_name="fee_calculator",
            status="ok",
            arguments=arguments,
            result={
                "service": entry.get("service"),
                "fee_pkr": fee,
                "fee_display": fee_text,
                "processing_type": processing_type,
                "breakdown": breakdown,
                "verification_status": status_value,
                "source_url": entry.get("source_url"),
                "effective_date": entry.get("effective_date"),
            },
            human_readable=human,
            notes=notes,
            source_refs=source_refs,
        )


# ---------------------------------------------------------------
# Tool B: Processing-Date Calculator
# ---------------------------------------------------------------
class ProcessingDateCalculator:
    """Estimates completion dates using ONLY published rules or explicit
    user-provided durations - never invented numbers."""

    def __init__(self, settings: Settings):
        self.path = resolve_path(settings.tools.service_rules)
        self._data: Dict[str, Any] = {}
        if self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
        self.working_days = set(settings.tools.working_days)
        self.weekend = set(settings.tools.weekend)

    # ---- date arithmetic ----------------------------------------
    def add_working_days(self, start: date, n: int) -> Tuple[date, int]:
        """Add n working days (skip weekend). Returns (end_date, skipped)."""
        current = start
        skipped = 0
        remaining = n
        while remaining > 0:
            current = current + timedelta(days=1)
            if current.weekday() in self.weekend:
                skipped += 1
                continue
            remaining -= 1
        return current, skipped

    def add_calendar_days(self, start: date, n: int) -> Tuple[date, int]:
        end = start + timedelta(days=n)
        skipped = sum(
            1
            for offset in range(1, n + 1)
            if (start + timedelta(days=offset)).weekday() in self.weekend
        )
        return end, skipped

    # ---- rule lookup ---------------------------------------------
    def find_rule(self, service: str, processing_type: Optional[str]) -> Optional[Dict[str, Any]]:
        candidates = []
        for rule in self._data.get("rules", []):
            if rule.get("service") != service:
                continue
            attrs = rule.get("attributes", {}) or {}
            if processing_type and attrs.get("processing_type") not in (None, processing_type):
                continue
            if not processing_type and "processing_type" in attrs:
                continue  # do not apply 'normal' rule when user said nothing? keep strict
            candidates.append(rule)
        if not candidates:
            return None
        # prefer the rule that exactly matches the processing type
        for rule in candidates:
            if processing_type and (rule.get("attributes") or {}).get("processing_type") == processing_type:
                return rule
        return candidates[0]

    # ---- main entry ----------------------------------------------
    def estimate(
        self,
        service: str,
        start_date: date,
        processing_type: Optional[str] = None,
        user_days: Optional[int] = None,
        counting: Optional[str] = None,
    ) -> ToolResult:
        arguments: Dict[str, Any] = {
            "service": service,
            "start_date": start_date.isoformat(),
            "processing_type": processing_type,
            "user_days": user_days,
            "counting": counting,
        }
        rule = self.find_rule(service, processing_type)
        published = None
        if rule:
            published = rule.get("published_processing")

        # Case 1: officially published duration exists
        if published and published.get("value"):
            days = int(published["value"])
            unit = published.get("unit", "working_days")
            is_working = unit == "working_days"
            if is_working:
                end, skipped = self.add_working_days(start_date, days)
            else:
                end, skipped = self.add_calendar_days(start_date, days)
            human = (
                f"Officially published processing time for {service} "
                f"({processing_type or 'standard'}): {days} "
                f"{'working' if is_working else 'calendar'} days. Submitting "
                f"on {start_date.strftime('%d %B %Y')} (a "
                f"{start_date.strftime('%A')}), the document is expected "
                f"around {end.strftime('%d %B %Y')} ({end.strftime('%A')}). "
                f"Counting convention: {'Saturdays and Sundays skipped' if is_working else 'all days counted'}"
                + (f"; {skipped} weekend days skipped." if is_working else "")
                + f" Source: {rule.get('source_name')}."
            )
            notes = []
            if rule.get("note"):
                notes.append(rule["note"])
            return ToolResult(
                tool_name="processing_date_calculator",
                status="ok",
                arguments=arguments,
                result={
                    "basis": "officially_published",
                    "start_date": start_date.isoformat(),
                    "expected_date": end.isoformat(),
                    "expected_date_display": end.strftime("%d %B %Y"),
                    "duration_days": days,
                    "counting_convention": unit,
                    "weekend_days_skipped": skipped,
                    "is_official": True,
                    "source_url": rule.get("source_url"),
                },
                human_readable=human,
                notes=notes,
                source_refs=[rule.get("source_url", "")],
            )

        # Case 2: no published rule, but the user stated a duration
        if user_days:
            unit = counting or "working_days"
            is_working = unit == "working_days"
            if is_working:
                end, skipped = self.add_working_days(start_date, user_days)
            else:
                end, skipped = self.add_calendar_days(start_date, user_days)
            human = (
                f"Estimate (NOT official): you provided {user_days} "
                f"{'working' if is_working else 'calendar'} days for {service}. "
                f"Starting {start_date.strftime('%d %B %Y')}, expect around "
                f"{end.strftime('%d %B %Y')} ({end.strftime('%A')})."
                + (f" {skipped} weekend days skipped." if is_working else "")
                + " The government has not published an official duration "
                "for this service; verify with the authority."
            )
            return ToolResult(
                tool_name="processing_date_calculator",
                status="ok",
                arguments=arguments,
                result={
                    "basis": "user_provided_estimate",
                    "start_date": start_date.isoformat(),
                    "expected_date": end.isoformat(),
                    "expected_date_display": end.strftime("%d %B %Y"),
                    "duration_days": user_days,
                    "counting_convention": unit,
                    "weekend_days_skipped": skipped,
                    "is_official": False,
                },
                human_readable=human,
            )

        # Case 3: honest 'unavailable'
        note = (rule or {}).get("note") or (
            f"No official processing duration is published for {service}."
        )
        return ToolResult(
            tool_name="processing_date_calculator",
            status="unavailable",
            arguments=arguments,
            human_readable=(
                f"I cannot estimate when a {service} request will be "
                "completed: the authority has not published an official "
                "processing duration, and you did not provide one. "
                f"{note} Please check the official website or tell me the "
                "expected duration and I will calculate the date."
            ),
            notes=["Deliberately refusing to invent a number."],
            source_refs=[(rule or {}).get("source_url", "")],
        )
