"""Tests for retrieval and citation helpers."""
import pytest

from src.citations import (
    build_source_list,
    extract_citation_numbers,
    format_context,
    looks_like_refusal,
    validate_citations,
)
from src.retrieval import VectorStoreEmptyError
from src.vector_store import VectorStore


def test_top_k_and_metadata(retriever):
    chunks = retriever.retrieve("passport fee 36 pages 5 years", k=2)
    assert len(chunks) == 2
    for chunk in chunks:
        assert chunk.score is not None
        assert chunk.document_id
        assert chunk.source_url.startswith("https://")
    # the passport-fee chunk should outrank the licence chunk
    assert chunks[0].category == "passport"


def test_empty_store_raises(embedder, settings):
    store = VectorStore(dimension=embedder.dimension)
    from src.retrieval import Retriever

    retriever = Retriever(embedder, store, settings)
    with pytest.raises(VectorStoreEmptyError):
        retriever.retrieve("anything")


def test_format_context_numbers_sources(sample_chunks):
    block = format_context(sample_chunks)
    assert "[1]" in block and "[2]" in block and "[3]" in block
    assert "Official source:" in block
    assert sample_chunks[0].document_title in block


def test_extract_and_validate_citations():
    answer = "The fee is Rs 9,000 [1] and urgent is Rs 15,000 [2]."
    assert extract_citation_numbers(answer) == [1, 2]
    assert validate_citations(answer, n_sources=3) == []
    issues = validate_citations("Fee is 9,000 [7].", n_sources=3)
    assert any("non-existent" in i for i in issues)
    issues = validate_citations(
        "The passport fee for a 36-page five-year booklet under the normal "
        "processing category is charged according to the official government "
        "fee table published by the Directorate General of Immigration and "
        "Passports for ordinary machine-readable passports in Pakistan.",
        n_sources=3)
    assert any("no [n] citations" in i for i in issues)


def test_refusal_detection():
    assert looks_like_refusal(
        "The information is not contained in the collected official documents.")
    assert looks_like_refusal("I could not find that in my documents.")
    assert not looks_like_refusal("The fee is Rs 9,000 [1].")


def test_build_source_list(sample_chunks):
    sources = build_source_list(sample_chunks[:2])
    assert sources[0]["number"] == 1
    assert sources[1]["number"] == 2
    assert "excerpt" in sources[0] and "url" in sources[0]
