"""Token-aware text chunking with overlap (assignment Part A).

Splits each document into chunks of ~300 tokens with ~50 tokens of overlap
(configurable in settings.yaml), keeps citation metadata (document id,
title, URL, page number, section, category) on every chunk, and never
splits in the middle of a sentence if avoidable.
"""
from __future__ import annotations

import hashlib
import re
from typing import List, Optional, Tuple

from src.config import ChunkingSettings
from src.logging_config import get_logger
from src.schemas import Chunk

logger = get_logger("chunking")

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


class TokenCounter:
    """Counts tokens with the embedding model's own tokenizer when possible,
    otherwise with a documented heuristic (1 token ~ 1.3 words)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 prefer_real: bool = True):
        self.backend = "heuristic"
        self._tokenizer = None
        if prefer_real:
            try:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.backend = "minilm_tokenizer"
            except Exception:  # offline / not installed yet
                self._tokenizer = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        return max(1, round(len(text.split()) * 1.3))

    def truncate_tail(self, text: str, max_tokens: int) -> str:
        """Return at most the last ``max_tokens`` tokens of ``text``."""
        if max_tokens <= 0:
            return ""
        words = text.split()
        # heuristic: tokens ~= words*1.3, so take fewer words to stay under
        approx_words = max(1, int(max_tokens / 1.3))
        if self._tokenizer is None:
            return " ".join(words[-approx_words:])
        # exact: walk back until we are within budget
        tail = words[-approx_words:]
        while tail and self.count(" ".join(tail)) > max_tokens:
            tail = tail[1:]
        return " ".join(tail)


def _sentences_with_pages(
    page_texts: List[Tuple[int, str]],
) -> List[Tuple[int, str]]:
    """Break cleaned pages into sentence-ish units, tracking the page no."""
    units: List[Tuple[int, str]] = []
    for page_no, text in page_texts:
        for block in text.split("\n"):
            block = block.strip()
            if not block:
                continue
            parts = _SENTENCE_SPLIT.split(block)
            buffer = ""
            for part in parts:
                if len(buffer) + len(part) < 400:
                    buffer = f"{buffer} {part}".strip()
                else:
                    if buffer:
                        units.append((page_no, buffer))
                    buffer = part
            if buffer:
                units.append((page_no, buffer))
    return units


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def chunk_text(
    text: str,
    document_id: str = "doc",
    document_title: str = "",
    source_url: str = "",
    source_name: str = "",
    category: str = "",
    collection_date: str = "",
    section: Optional[str] = None,
    settings: Optional[ChunkingSettings] = None,
    counter: Optional[TokenCounter] = None,
) -> List[Chunk]:
    """Chunk a plain text string (used by tests and simple imports)."""
    return chunk_document(
        document_id=document_id,
        document_title=document_title,
        page_texts=[(1, text)],
        settings=settings or ChunkingSettings(),
        counter=counter,
        source_url=source_url,
        source_name=source_name,
        category=category,
        collection_date=collection_date,
        section=section,
    )


def _split_oversized_units(
    units: List[Tuple[int, str]], counter: TokenCounter, target: int
) -> List[Tuple[int, str]]:
    """Split any single unit whose token count exceeds ``target``."""
    result: List[Tuple[int, str]] = []
    for page_no, text in units:
        if counter.count(text) <= target:
            result.append((page_no, text))
            continue
        words = text.split()
        buffer: List[str] = []
        buffer_tokens = 0
        for word in words:
            buffer.append(word)
            buffer_tokens += counter.count(word)
            if buffer_tokens >= target:
                result.append((page_no, " ".join(buffer)))
                buffer, buffer_tokens = [], 0
        if buffer:
            result.append((page_no, " ".join(buffer)))
    return result


def chunk_document(
    document_id: str,
    document_title: str,
    page_texts: List[Tuple[int, str]],
    settings: ChunkingSettings,
    counter: Optional[TokenCounter] = None,
    source_url: str = "",
    source_name: str = "",
    category: str = "",
    collection_date: str = "",
    section: Optional[str] = None,
) -> List[Chunk]:
    """Split one document into overlapping, metadata-preserving chunks."""
    if counter is None:
        counter = TokenCounter(prefer_real=False)
    units = _sentences_with_pages(page_texts)
    if not units:
        return []
    units = _split_oversized_units(units, counter, settings.target_tokens)

    chunks: List[Chunk] = []
    current_units: List[Tuple[int, str]] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current_units, current_tokens
        if not current_units:
            return
        text = " ".join(u for _, u in current_units).strip()
        if not text:
            current_units, current_tokens = [], 0
            return
        chunks.append(
            Chunk(
                chunk_id="",
                document_id=document_id,
                document_title=document_title,
                source_url=source_url,
                source_name=source_name,
                category=category,
                page_number=current_units[0][0],
                section=section,
                collection_date=collection_date,
                text=text,
                token_count=counter.count(text),
                chunk_index=len(chunks),
                content_hash=_content_hash(text),
            )
        )
        current_units, current_tokens = [], 0

    overlap_tail = ""
    for page_no, unit in units:
        unit_tokens = counter.count(unit)
        if current_tokens and current_tokens + unit_tokens > settings.target_tokens:
            flush()
            if overlap_tail:
                # start the next chunk with the tail of the previous one
                current_units = [(page_no, overlap_tail)]
                current_tokens = counter.count(overlap_tail)
        current_units.append((page_no, unit))
        current_tokens += unit_tokens
        joined = " ".join(u for _, u in current_units)
        overlap_tail = counter.truncate_tail(joined, settings.overlap_tokens)

    flush()

    # merge a too-short final chunk into the previous one
    if len(chunks) >= 2 and chunks[-1].token_count < settings.min_chunk_tokens:
        last = chunks.pop()
        prev = chunks[-1]
        merged_text = f"{prev.text} {last.text}".strip()
        prev.text = merged_text
        prev.token_count = counter.count(merged_text)
        prev.content_hash = _content_hash(merged_text)

    for idx, chunk in enumerate(chunks):
        chunk.chunk_index = idx
        chunk.chunk_id = f"{chunk.document_id}::c{idx:03d}::{chunk.content_hash[:8]}"
    logger.debug("Document %s produced %d chunks", document_id, len(chunks))
    return chunks
