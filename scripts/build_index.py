#!/usr/bin/env python3
"""Build (or extend) the FAISS vector index from the corpus.

Pipeline: load CSV -> load documents -> clean -> chunk (~300 tokens,
50 overlap) -> embed (all-MiniLM-L6-v2 on CPU) -> build/save FAISS.

Commands:
    python scripts/build_index.py              # full rebuild (default)
    python scripts/build_index.py --incremental
    python scripts/build_index.py --backend hashing   # offline fallback
"""
from __future__ import annotations

import argparse
import sys
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import time
from pathlib import Path

from src.config import ensure_dir, get_settings, resolve_path
from src.document_cleaner import clean_document
from src.document_loader import load_corpus
from src.chunking import chunk_document, TokenCounter
from src.embeddings import get_embedder
from src.logging_config import get_logger, setup_logging
from src.vector_store import VectorStore

logger = get_logger("build_index")


def write_processed_text(records, out_dir: Path) -> None:
    """Save cleaned text for transparency (optional, cheap)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for record in records:
        cleaned = clean_document(record.page_texts)
        text = "\n\n".join(f"[page {p}]\n{t}" for p, t in cleaned)
        (out_dir / f"{record.document_id}.txt").write_text(
            text, encoding="utf-8"
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--incremental", action="store_true",
                        help="add new documents to the existing index")
    parser.add_argument("--backend", default=None,
                        choices=["minilm", "hashing"],
                        help="override the embedding backend")
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.backend:
        settings.embedding.backend = args.backend
    setup_logging(settings.logging.level, resolve_path(settings.logging.file))

    started = time.time()
    print(f"1) Loading corpus metadata from {settings.paths.metadata_csv}")
    try:
        records, failures, problems = load_corpus(settings.paths.metadata_csv)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    if not records:
        print("ERROR: no documents could be loaded. Check "
              "reports/corpus inventory: python scripts/validate_corpus.py")
        return 1
    for failure in failures:
        print(f"   skipped {failure['document_id']}: {failure['reason'][:90]}")
    print(f"   loaded {len(records)} documents "
          f"({len(failures)} skipped, {len(problems)} notes)")

    print("2) Loading embedding backend "
          f"'{settings.embedding.backend}' (first MiniLM run downloads ~80 MB)")
    embedder = get_embedder(settings.embedding)
    print(f"   backend: {embedder.name}, dimension {embedder.dimension}")

    print("3) Cleaning and chunking documents")
    counter = TokenCounter(settings.embedding.model_name, prefer_real=False)
    all_chunks = []
    for record in records:
        cleaned_pages = clean_document(record.page_texts)
        chunks = chunk_document(
            document_id=record.document_id,
            document_title=record.title,
            page_texts=cleaned_pages,
            settings=settings.chunking,
            counter=counter,
            source_url=record.source_url,
            source_name=record.source_name,
            category=record.category,
            collection_date=record.collection_date,
            section=record.section or None,
        )
        all_chunks.extend(chunks)
    if not all_chunks:
        print("ERROR: chunking produced 0 chunks - documents have no text "
              "(scanned PDFs?). See DATA_COLLECTION_GUIDE.md.")
        return 1
    avg_tokens = sum(c.token_count for c in all_chunks) / len(all_chunks)
    print(f"   {len(all_chunks)} chunks (avg {avg_tokens:.0f} tokens)")

    print("4) Computing embeddings (CPU)")
    store_dir = ensure_dir(settings.paths.vector_store_dir)
    if args.incremental and (store_dir / "index.faiss").exists():
        store, warnings = VectorStore.load(store_dir, expected_embedder=embedder.name)
        for warning in warnings:
            print(f"   WARNING: {warning}")
        known_hashes = {c.content_hash for c in store.chunks}
        new_chunks = [c for c in all_chunks if c.content_hash not in known_hashes]
        print(f"   incremental: {len(new_chunks)} new chunks "
              f"({len(all_chunks) - len(new_chunks)} already indexed)")
        if new_chunks:
            vectors = embedder.embed([c.text for c in new_chunks])
            store.add(new_chunks, vectors)
    else:
        vectors = embedder.embed([c.text for c in all_chunks])
        store = VectorStore.build(all_chunks, vectors)

    print("5) Saving FAISS index")
    store.save(store_dir, embedder_name=embedder.name)

    issues = store.validate()
    if issues:
        for issue in issues:
            print(f"   INTEGRITY WARNING: {issue}")
    else:
        print("   integrity check passed")

    processed_dir = resolve_path(settings.paths.processed_documents_dir)
    write_processed_text(records, processed_dir)

    elapsed = time.time() - started
    print(f"\nDone in {elapsed:.1f}s: {len(store)} chunks indexed in "
          f"{store_dir}. Test it with:  python scripts/build_index.py --help")
    return 0


if __name__ == "__main__":
    sys.exit(main())
