"""Tests for the offline HashingEmbedder backend."""
import numpy as np


def test_deterministic_and_normalized(embedder):
    v1 = embedder.embed_one("passport fee table")
    v2 = embedder.embed_one("passport fee table")
    assert np.allclose(v1, v2)
    assert embedder.dimension == 384
    assert abs(np.linalg.norm(v1) - 1.0) < 1e-5  # L2 normalized


def test_different_texts_differ(embedder):
    a = embedder.embed_one("passport fee table")
    b = embedder.embed_one("driving licence courier fee")
    assert not np.allclose(a, b)


def test_batch_shape(embedder):
    vectors = embedder.embed(["one", "two", "three"])
    assert vectors.shape == (3, embedder.dimension)
    assert vectors.dtype == np.float32


def test_similarity_ranks_lexical_overlap(embedder):
    q = embedder.embed_one("passport urgent fee")
    same = embedder.embed_one("passport urgent fee extra words")
    other = embedder.embed_one("weather forecast weekend")
    assert float(q @ same) > float(q @ other)
