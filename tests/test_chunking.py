"""Tests for chunking (~300 tokens, overlap, metadata, page tracking)."""
from src.chunking import TokenCounter, chunk_document, chunk_text


def test_token_counter_heuristic():
    counter = TokenCounter(prefer_real=False)
    assert counter.count("") == 0
    assert counter.count("one two three") == round(3 * 1.3)
    tail = counter.truncate_tail("a b c d e f g h", 2)
    assert len(tail.split()) <= 2


def test_chunk_text_respects_target_tokens():
    counter = TokenCounter(prefer_real=False)
    settings_settings_target = 30
    from src.config import ChunkingSettings

    cfg = ChunkingSettings(target_tokens=settings_settings_target,
                           overlap_tokens=6, min_chunk_tokens=5)
    text = ("The passport office charges official fees for each category. " * 30)
    chunks = chunk_text(text, document_id="T-01", settings=cfg, counter=counter)
    assert len(chunks) > 1
    assert all(c.token_count <= settings_settings_target + cfg.overlap_tokens + 10 for c in chunks)


def test_overlap_between_chunks():
    from src.config import ChunkingSettings

    counter = TokenCounter(prefer_real=False)
    cfg = ChunkingSettings(target_tokens=25, overlap_tokens=8, min_chunk_tokens=5)
    text = " ".join(f"sentence number {i} about passport fees." for i in range(20))
    chunks = chunk_text(text, document_id="T-02", settings=cfg, counter=counter)
    if len(chunks) > 1:
        tail_of_first = chunks[0].text.split()[-6:]
        head_of_second = chunks[1].text.split()[:6]
        assert any(word in head_of_second for word in tail_of_first), \
            "expected some overlap between consecutive chunks"


def test_metadata_propagates_and_ids_unique():
    from src.config import ChunkingSettings

    counter = TokenCounter(prefer_real=False)
    cfg = ChunkingSettings(target_tokens=20, overlap_tokens=5, min_chunk_tokens=4)
    chunks = chunk_text(
        "Fee content. " * 40, document_id="PASS-01",
        document_title="Fees", source_url="https://dgip.gov.pk/x",
        source_name="DGI&P", category="passport",
        collection_date="2026-11-27", settings=cfg, counter=counter,
    )
    assert len(chunks) > 1
    ids = {c.chunk_id for c in chunks}
    assert len(ids) == len(chunks)
    for chunk in chunks:
        assert chunk.document_id == "PASS-01"
        assert chunk.document_title == "Fees"
        assert chunk.source_url == "https://dgip.gov.pk/x"
        assert chunk.category == "passport"
        assert chunk.content_hash


def test_page_tracking():
    from src.config import ChunkingSettings

    counter = TokenCounter(prefer_real=False)
    cfg = ChunkingSettings(target_tokens=15, overlap_tokens=4, min_chunk_tokens=3)
    pages = [(1, "page one text about fees. " * 15),
             (2, "page two text about delivery. " * 15)]
    chunks = chunk_document(
        document_id="P-01", document_title="Doc", page_texts=pages,
        settings=cfg, counter=counter,
    )
    assert chunks, "expected chunks"
    assert any(c.page_number == 1 for c in chunks)
    assert any(c.page_number == 2 for c in chunks)


def test_short_tail_chunk_merged():
    from src.config import ChunkingSettings

    counter = TokenCounter(prefer_real=False)
    cfg = ChunkingSettings(target_tokens=18, overlap_tokens=4, min_chunk_tokens=12)
    text = ("long sentence about passport requirements and fees. " * 12)
    text += "tiny end."
    chunks = chunk_text(text, document_id="T-03", settings=cfg, counter=counter)
    assert all(c.token_count >= 12 for c in chunks[:-1])
    assert "tiny end" in chunks[-1].text
