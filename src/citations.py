"""Citation helpers: numbered source blocks, citation checking, refusals.

The assignment requires answers that cite sources as [1], [2], ... and a
clear 'not in the documents' message when the context is insufficient.
These helpers keep that behaviour consistent across agents and evaluation.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from src.schemas import Chunk

_CITATION_RE = re.compile(r"\[(\d{1,2})\]")

# Phrases that indicate the system correctly refused instead of guessing.
REFUSAL_MARKERS = [
    "not contained in",
    "not found in",
    "could not find",
    "cannot find",
    "can't find",
    "no relevant information",
    "i do not have",
    "i don't have",
    "not able to answer",
    "cannot answer",
    "can't answer",
    "out of scope",
    "outside the scope",
    "not covered by the",
    "please check the official",
    "recommend consulting",
    "i don't know",
    "i do not know",
]


def format_context(chunks: List[Chunk], max_chars_per_chunk: int = 1200) -> str:
    """Render retrieved chunks as a numbered context block for the prompt."""
    if not chunks:
        return "(No documents were retrieved.)"
    blocks: List[str] = []
    for number, chunk in enumerate(chunks, start=1):
        page = f", page {chunk.page_number}" if chunk.page_number else ""
        excerpt = chunk.text.strip()
        if len(excerpt) > max_chars_per_chunk:
            excerpt = excerpt[:max_chars_per_chunk] + " ..."
        blocks.append(
            f"[{number}] Title: {chunk.document_title}\n"
            f"Official source: {chunk.source_name} - {chunk.source_url}{page}\n"
            f"Collected: {chunk.collection_date or 'unknown'}\n"
            f"Text:\n{excerpt}\n"
        )
    return "\n".join(blocks)


def extract_citation_numbers(answer: str) -> List[int]:
    """Return the sorted unique [n] citation numbers used in an answer."""
    return sorted({int(m) for m in _CITATION_RE.findall(answer or "")})


def validate_citations(answer: str, n_sources: int) -> List[str]:
    """Return problems with the citations used in ``answer``.

    An answer grounded in retrieved documents should:
      * only cite numbers that exist in [1]..[n_sources]
      * cite at least one source (unless it is a refusal)
    """
    issues: List[str] = []
    if n_sources == 0:
        return issues
    used = extract_citation_numbers(answer)
    out_of_range = [n for n in used if n < 1 or n > n_sources]
    if out_of_range:
        issues.append(
            f"Answer cites non-existent sources {out_of_range}; "
            f"only [1]..[{n_sources}] were retrieved."
        )
    if not used and len(answer) > 200 and not looks_like_refusal(answer):
        issues.append("Answer contains no [n] citations despite having sources.")
    return issues


def looks_like_refusal(answer: str, extra_markers: List[str] | None = None) -> bool:
    """Heuristic: does this answer say the information is not available?"""
    if not answer:
        return False
    markers = REFUSAL_MARKERS + list(extra_markers or [])
    low = answer.lower()
    return any(marker in low for marker in markers)


def build_source_list(chunks: List[Chunk]) -> List[Dict[str, Any]]:
    """UI-friendly source list (one entry per cited/used chunk)."""
    sources: List[Dict[str, Any]] = []
    for number, chunk in enumerate(chunks, start=1):
        sources.append(
            {
                "number": number,
                "document_id": chunk.document_id,
                "title": chunk.document_title,
                "source_name": chunk.source_name,
                "url": chunk.source_url,
                "page": chunk.page_number,
                "section": chunk.section,
                "excerpt": (chunk.text[:280] + "...") if len(chunk.text) > 280 else chunk.text,
                "score": chunk.score,
                "collection_date": chunk.collection_date,
            }
        )
    return sources
