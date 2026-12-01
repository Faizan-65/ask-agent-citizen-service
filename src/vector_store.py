"""FAISS vector store with persistence, dedup and integrity checks.

Layout inside ``vector_store/``:
    index.faiss      - the FAISS IndexFlatIP (inner product = cosine,
                       because all vectors are L2-normalised)
    chunks.jsonl     - one JSON line per chunk (full citation metadata)
    meta.json        - dimension, count, embedder name, creation time

The store is rebuilt with  python scripts/build_index.py  and must match
the embedding backend that created it (name is checked on load).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np

from src.logging_config import get_logger
from src.schemas import Chunk

# shortcut: faiss + torch both bundle their own OpenMP runtime; running both
# multi-threaded in one process segfaults on some macOS setups. Single-threaded
# faiss is plenty fast for this corpus size, so just force it instead of
# chasing OpenMP build flags. Upgrade if the corpus grows into the 100k+ range.
faiss.omp_set_num_threads(1)

logger = get_logger("vector_store")

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.jsonl"
META_FILE = "meta.json"


class VectorStoreError(RuntimeError):
    """Raised for corrupt or incompatible stores."""


class VectorStore:
    """A small, transparent FAISS wrapper (easy to explain in the viva)."""

    def __init__(self, dimension: int):
        self.dimension = int(dimension)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks: List[Chunk] = []
        self._hashes: set = set()

    # ------------------------------------------------ build / add
    @classmethod
    def build(cls, chunks: List[Chunk], embeddings: np.ndarray) -> "VectorStore":
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                "must have the same length."
            )
        store = cls(dimension=int(embeddings.shape[1]))
        store.add(chunks, embeddings)
        return store

    def add(self, chunks: List[Chunk], embeddings: np.ndarray) -> int:
        """Add chunks, skipping duplicates by content hash. Returns added count."""
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Embeddings must be (n, {self.dimension}), got {embeddings.shape}."
            )
        fresh_chunks: List[Chunk] = []
        fresh_vectors: List[np.ndarray] = []
        seen_hashes = set(self._hashes)  # updated inside the loop so that
        for chunk, vector in zip(chunks, embeddings):  # within-batch dupes
            if not chunk.content_hash:                 # are also caught
                import hashlib

                chunk.content_hash = hashlib.sha256(
                    chunk.text.encode("utf-8")
                ).hexdigest()[:16]
            if chunk.content_hash in seen_hashes:
                logger.debug("Skipping duplicate chunk %s", chunk.chunk_id)
                continue
            seen_hashes.add(chunk.content_hash)
            chunk_copy = chunk.model_copy(update={"score": None})
            fresh_chunks.append(chunk_copy)
            fresh_vectors.append(vector.astype(np.float32))
        if fresh_chunks:
            matrix = np.vstack(fresh_vectors).astype(np.float32)
            self.index.add(matrix)
            self.chunks.extend(fresh_chunks)
            self._hashes = seen_hashes
        return len(fresh_chunks)

    # ------------------------------------------------ search
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[Chunk, float]]:
        """Return the top-k (chunk, cosine_score) pairs, best first."""
        total = int(self.index.ntotal)
        if total == 0:
            return []
        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Query embedding has dim {query.shape[1]}, expected {self.dimension}."
            )
        scores, indices = self.index.search(query, min(k, total))
        results: List[Tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[int(idx)].model_copy(
                update={"score": float(score)}
            )
            results.append((chunk, float(score)))
        return results

    # ------------------------------------------------ persistence
    def save(self, directory: str | Path, embedder_name: str = "unknown") -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / INDEX_FILE))
        with (directory / CHUNKS_FILE).open("w", encoding="utf-8") as handle:
            for chunk in self.chunks:
                handle.write(chunk.model_dump_json() + "\n")
        meta = {
            "dimension": self.dimension,
            "count": int(self.index.ntotal),
            "embedder_name": embedder_name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "format_version": 1,
        }
        (directory / META_FILE).write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        logger.info("Vector store saved to %s (%d chunks)", directory, meta["count"])
        return directory

    @classmethod
    def load(
        cls,
        directory: str | Path,
        expected_embedder: Optional[str] = None,
    ) -> Tuple["VectorStore", List[str]]:
        """Load a saved store. Returns (store, warnings)."""
        directory = Path(directory)
        index_path = directory / INDEX_FILE
        chunks_path = directory / CHUNKS_FILE
        meta_path = directory / META_FILE
        missing = [str(p) for p in (index_path, chunks_path, meta_path) if not p.exists()]
        if missing:
            raise VectorStoreError(
                "Vector store files missing in "
                f"{directory}: {missing}. Build it with:  python scripts/build_index.py"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        warnings: List[str] = []
        if expected_embedder and meta.get("embedder_name") != expected_embedder:
            warnings.append(
                f"Index was built with embedder '{meta.get('embedder_name')}' but "
                f"you are querying with '{expected_embedder}'. Similarity scores "
                "will be wrong - rebuild the index (python scripts/build_index.py)."
            )
        index = faiss.read_index(str(index_path))
        store = cls(dimension=int(index.d))
        store.index = index
        chunks: List[Chunk] = []
        with chunks_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    chunks.append(Chunk.model_validate_json(line))
        store.chunks = chunks
        store._hashes = {c.content_hash for c in chunks if c.content_hash}
        issues = store.validate()
        warnings.extend(issues)
        logger.info("Vector store loaded from %s (%d chunks)", directory, len(chunks))
        return store, warnings

    # ------------------------------------------------ integrity
    def validate(self) -> List[str]:
        """Return a list of integrity problems (empty list = healthy)."""
        issues: List[str] = []
        total = int(self.index.ntotal)
        if total != len(self.chunks):
            issues.append(
                f"FAISS index has {total} vectors but {len(self.chunks)} chunk "
                "records exist. Rebuild the index."
            )
        if self.chunks and self.chunks[0].token_count <= 0:
            issues.append("Chunk records have no token counts - suspicious.")
        dupes = len(self.chunks) - len({c.content_hash for c in self.chunks})
        if dupes > 0:
            issues.append(f"{dupes} duplicate chunk hashes found in metadata.")
        return issues

    def __len__(self) -> int:
        return int(self.index.ntotal)
