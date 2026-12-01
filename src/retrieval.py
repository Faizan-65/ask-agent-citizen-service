"""Semantic retrieval over the FAISS store (assignment: top 3-5 chunks)."""
from __future__ import annotations

from typing import List, Optional

from src.config import Settings
from src.embeddings import BaseEmbedder
from src.logging_config import get_logger
from src.schemas import Chunk
from src.vector_store import VectorStore

logger = get_logger("retrieval")


class VectorStoreEmptyError(RuntimeError):
    """Raised when retrieval is attempted before the index was built."""


class Retriever:
    """Embeds the query and searches the FAISS index."""

    def __init__(self, embedder: BaseEmbedder, store: VectorStore, settings: Settings):
        self.embedder = embedder
        self.store = store
        self.settings = settings

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Chunk]:
        """Return up to k chunks (with .score set), best first."""
        top_k = k or self.settings.retrieval.top_k
        if len(self.store) == 0:
            raise VectorStoreEmptyError(
                "The vector store is empty. Build it first:  "
                "python scripts/build_index.py"
            )
        query_vector = self.embedder.embed_one(query)
        pairs = self.store.search(query_vector, k=top_k)
        chunks = [chunk for chunk, _score in pairs]
        best = chunks[0].score if chunks and chunks[0].score is not None else 0.0
        if chunks and best < self.settings.retrieval.score_threshold_warn:
            logger.info(
                "Low retrieval confidence (best score %.3f) for query: %s",
                best, query[:60],
            )
        return chunks

    def retrieve_with_scores(self, query: str, k: Optional[int] = None):
        top_k = k or self.settings.retrieval.top_k
        if len(self.store) == 0:
            raise VectorStoreEmptyError(
                "The vector store is empty. Build it first:  "
                "python scripts/build_index.py"
            )
        return self.store.search(self.embedder.embed_one(query), k=top_k)
