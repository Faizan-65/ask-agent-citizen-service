"""Tests for the FAISS vector store: build, dedup, save/load, integrity."""
import numpy as np

from src.schemas import Chunk
from src.vector_store import VectorStore, VectorStoreError


def _chunk(i, text="some text"):
    return Chunk(chunk_id=f"D::c{i:03d}::hash{i}", document_id="D",
                 document_title="Doc", text=text, token_count=3,
                 chunk_index=i, content_hash=f"hash{i}")


def test_build_and_search_ranking(embedder, sample_chunks):
    vectors = embedder.embed([c.text for c in sample_chunks])
    store = VectorStore.build(sample_chunks, vectors)
    assert len(store) == 3
    query = embedder.embed_one("how much is the passport fee")
    results = store.search(query, k=2)
    assert len(results) == 2
    scores = [s for _c, s in results]
    assert scores[0] >= scores[1]  # sorted best-first
    assert results[0][0].score is not None


def test_duplicate_content_skipped(embedder, sample_chunks):
    vectors = embedder.embed([c.text for c in sample_chunks])
    store = VectorStore.build(sample_chunks, vectors)
    added = store.add([sample_chunks[0]], vectors[:1])
    assert added == 0 and len(store) == 3


def test_save_load_roundtrip(tmp_path, embedder, sample_chunks):
    vectors = embedder.embed([c.text for c in sample_chunks])
    store = VectorStore.build(sample_chunks, vectors)
    store.save(tmp_path, embedder_name=embedder.name)
    loaded, warnings = VectorStore.load(tmp_path, expected_embedder=embedder.name)
    assert not warnings
    assert len(loaded) == 3
    assert loaded.chunks[0].document_title == sample_chunks[0].document_title
    query = embedder.embed_one("passport fee")
    assert len(loaded.search(query, k=2)) == 2


def test_embedder_mismatch_warns(tmp_path, embedder, sample_chunks):
    vectors = embedder.embed([c.text for c in sample_chunks])
    store = VectorStore.build(sample_chunks, vectors)
    store.save(tmp_path, embedder_name="minilm:some-model")
    _loaded, warnings = VectorStore.load(tmp_path, expected_embedder=embedder.name)
    assert any("rebuild the index" in w.lower() for w in warnings)


def test_missing_files_clear_error(tmp_path):
    try:
        VectorStore.load(tmp_path)
    except VectorStoreError as exc:
        assert "build_index" in str(exc)
    else:
        raise AssertionError("expected VectorStoreError")


def test_validate_detects_tamper(embedder, sample_chunks):
    vectors = embedder.embed([c.text for c in sample_chunks])
    store = VectorStore.build(sample_chunks, vectors)
    assert store.validate() == []
    store.chunks.append(_chunk(9))  # metadata without a vector
    issues = store.validate()
    assert any("vectors" in issue for issue in issues)
