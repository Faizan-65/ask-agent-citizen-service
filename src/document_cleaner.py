"""Text cleaning for government documents.

Goals: remove PDF noise (weird whitespace, page headers/footers repeated on
every page) while keeping the original wording - we never rewrite official
text, we only normalise formatting.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import List, Tuple

from src.logging_config import get_logger

logger = get_logger("cleaner")

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MANY_SPACES = re.compile(r"[ \t\u00a0]{2,}")
_MANY_BLANKS = re.compile(r"\n{3,}")
_LINE_TRAILING_WS = re.compile(r"[ \t]+$", flags=re.MULTILINE)


def clean_page_text(raw: str) -> str:
    """Normalise one page of text without changing its wording."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _MANY_SPACES.sub(" ", text)
    text = _LINE_TRAILING_WS.sub("", text)
    text = re.sub(r"\n +", "\n ", text)
    text = _MANY_BLANKS.sub("\n\n", text)
    return text.strip()


def _normalise_for_count(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def remove_repeated_headers_footers(
    pages: List[Tuple[int, str]], min_pages: int = 4, share: float = 0.6
) -> List[Tuple[int, str]]:
    """Drop lines that appear on >= ``share`` of pages (headers/footers).

    Only runs when the document has enough pages for the statistics to be
    meaningful. Numbers are masked before counting so 'Page 3 of 10' still
    matches 'Page 4 of 10'.
    """
    if len(pages) < min_pages:
        return pages
    counter: Counter[str] = Counter()
    for _, text in pages:
        seen = {_normalise_for_count(line) for line in text.split("\n")
                if line.strip() and len(line.strip()) > 2}
        counter.update(seen)
    threshold = max(min_pages, int(len(pages) * share))
    repeated = {line for line, count in counter.items() if count >= threshold}
    if not repeated:
        return pages
    cleaned: List[Tuple[int, str]] = []
    removed = 0
    for page_no, text in pages:
        kept_lines = []
        for line in text.split("\n"):
            if line.strip() and _normalise_for_count(line) in repeated:
                removed += 1
                continue
            kept_lines.append(line)
        cleaned.append((page_no, "\n".join(kept_lines).strip()))
    logger.debug("Removed %d repeated header/footer lines", removed)
    return cleaned


def clean_document(
    page_texts: List[Tuple[int, str]],
) -> List[Tuple[int, str]]:
    """Clean every page of a document, then strip repeated headers/footers."""
    cleaned = [(page_no, clean_page_text(text)) for page_no, text in page_texts]
    cleaned = [(p, t) for p, t in cleaned if t]
    cleaned = remove_repeated_headers_footers(cleaned)
    return cleaned
