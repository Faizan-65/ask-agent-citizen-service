"""Embedding backends (assignment requirement: open-source model, CPU).

* ``MiniLMEmbedder``  - sentence-transformers/all-MiniLM-L6-v2 (384 dims).
  Downloads ~80 MB from Hugging Face on first use, then works fully
  offline. Runs comfortably on a normal CPU.
* ``HashingEmbedder`` - deterministic offline fallback (no download). It
  hashes words into a 384-dim bag-of-words vector. Retrieval quality is
  much weaker than MiniLM; it exists so tests and demos work with zero
  internet. Do NOT use it for your final experiments.

Both backends return L2-normalised float32 vectors, so inner product in
FAISS equals cosine similarity.
"""
from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

from src.config import EmbeddingSettings
from src.logging_config import get_logger

logger = get_logger("embeddings")

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


class BaseEmbedder(ABC):
    """Common interface for all embedding backends."""

    name: str = "base"
    dimension: int = 0

    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Return an (n, dimension) float32 array of normalised vectors."""

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class MiniLMEmbedder(BaseEmbedder):
    """all-MiniLM-L6-v2 via sentence-transformers (CPU friendly)."""

    def __init__(self, settings: EmbeddingSettings):
        try:
            from sentence_transformers import SentenceTransformer
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run: "
                "pip install sentence-transformers  (or set "
                "EMBEDDING_BACKEND=hashing in .env for offline mode)."
            ) from exc
        # shortcut: torch's multi-threaded CPU ops segfault on some macOS
        # setups when faiss is also loaded in-process (both bundle OpenMP).
        # Single-threaded torch is plenty fast for this corpus size.
        torch.set_num_threads(1)
        self.name = f"minilm:{settings.model_name}"
        self.settings = settings
        logger.info("Loading embedding model %s (first run downloads ~80MB)",
                    settings.model_name)
        self._model = SentenceTransformer(settings.model_name, device=settings.device)
        dim_getter = getattr(self._model, "get_embedding_dimension", None) \
            or getattr(self._model, "get_sentence_embedding_dimension", None)
        dim = dim_getter() if dim_getter else None
        self.dimension = int(dim or settings.dimension)

    @property
    def tokenizer(self):
        """Expose the model tokenizer for exact token counting."""
        return getattr(self._model, "tokenizer", None)

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=self.settings.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder(BaseEmbedder):
    """Deterministic feature-hashing embedding (offline fallback).

    Each word is hashed to one of ``dimension`` buckets and counted; the
    vector is then L2-normalised. Same word order never matters, but real
    semantics (synonyms, paraphrases) are NOT captured - documented
    limitation, used only for offline tests/demos.
    """

    def __init__(self, settings: EmbeddingSettings):
        self.name = "hashing:offline"
        self.dimension = settings.dimension

    def _bucket(self, token: str) -> int:
        digest = hashlib.blake2b(token.lower().encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.dimension

    def embed(self, texts: List[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _TOKEN_RE.findall(text or ""):
                vectors[row, self._bucket(token)] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


def get_embedder(settings: EmbeddingSettings) -> BaseEmbedder:
    """Build the configured embedder.

    Raises a clear error if the MiniLM backend is requested but cannot be
    loaded - the caller (UI/scripts) decides whether to fall back.
    """
    backend = (settings.backend or "minilm").lower()
    if backend == "hashing":
        logger.info("Using offline HashingEmbedder (reduced quality).")
        return HashingEmbedder(settings)
    if backend == "minilm":
        return MiniLMEmbedder(settings)
    raise ValueError(
        f"Unknown embedding backend '{backend}'. Use 'minilm' or 'hashing'."
    )


def get_token_counter(model_name: str, embedder: Optional[BaseEmbedder] = None):
    """Token counter that reuses the loaded MiniLM tokenizer when possible."""
    from src.chunking import TokenCounter

    if isinstance(embedder, MiniLMEmbedder) and embedder.tokenizer is not None:
        counter = TokenCounter.__new__(TokenCounter)
        counter._tokenizer = embedder.tokenizer  # noqa: SLF001 - intentional reuse
        counter.backend = "minilm_tokenizer"
        return counter
    return TokenCounter(model_name=model_name, prefer_real=False)
