#!/usr/bin/env python3
"""Corpus validation and inventory report (data quality gate).

Checks:
  * every metadata row loads and extracts text
  * at least 30 valid documents (assignment minimum)
  * duplicates by content hash
  * documents referenced by data/test_questions.json exist
Writes reports/corpus_inventory.md.

    python scripts/validate_corpus.py
"""
from __future__ import annotations

import argparse
import json
import sys
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import time
from collections import Counter
from typing import Dict, List

from src.config import get_settings, resolve_path
from src.document_loader import load_corpus
from src.logging_config import get_logger, setup_logging

logger = get_logger("validate_corpus")

MIN_DOCUMENTS = 30


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min-documents", type=int, default=MIN_DOCUMENTS)
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.logging.level, resolve_path(settings.logging.file))

    print("Loading corpus...")
    records, failures, problems = load_corpus(settings.paths.metadata_csv)
    lines: List[str] = [
        "# Corpus inventory",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    category_counts = Counter(r.category for r in records)
    lines += ["## Document counts", "", "| Category | Documents |", "|---|---|"]
    for category, count in sorted(category_counts.items()):
        lines.append(f"| {category} | {count} |")
    lines += [f"| **TOTAL loaded** | **{len(records)}** |", ""]

    ok = True
    if len(records) < args.min_documents:
        ok = False
        lines += [
            f"WARNING: {len(records)} documents loaded, but the assignment "
            f"requires at least {args.min_documents}.",
            "Collect more documents (DATA_COLLECTION_GUIDE.md) and re-run "
            "python scripts/build_index.py",
            "",
        ]

    if failures:
        ok = False
        lines += ["## Failed documents (fix these)", ""]
        for failure in failures:
            lines.append(f"- **{failure['document_id']}** "
                         f"({failure['file']}): {failure['reason']}")
        lines.append("")

    if problems:
        lines += ["## Notes / warnings", ""]
        for problem in problems:
            lines.append(f"- {problem}")
        lines.append("")

    # duplicate check by content hash
    hashes: Dict[str, str] = {}
    duplicates: List[str] = []
    for record in records:
        import hashlib

        digest = hashlib.sha256(record.text.encode("utf-8")).hexdigest()[:16]
        if digest in hashes:
            duplicates.append(f"{record.document_id} duplicates {hashes[digest]}")
        hashes[digest] = record.document_id
    if duplicates:
        ok = False
        lines += ["## Duplicate documents (same extracted text)", ""]
        for dup in duplicates:
            lines.append(f"- {dup}")
        lines.append("")

    # coverage of test questions
    questions_path = resolve_path(settings.paths.test_questions)
    if questions_path.exists():
        data = json.loads(questions_path.read_text(encoding="utf-8"))
        expected_ids = set()
        for item in data:
            expected_ids.update(item.get("expected_source_doc_ids", []))
        corpus_ids = {r.document_id for r in records}
        missing = sorted(expected_ids - corpus_ids)
        if missing:
            lines += [
                "## Sources referenced by test questions but missing from "
                "the corpus", "",
            ]
            for doc_id in missing:
                lines.append(f"- {doc_id}")
            lines += [
                "",
                "Either collect these documents, or update "
                "expected_source_doc_ids in data/test_questions.json to the "
                "document ids you actually collected.",
                "",
            ]
        else:
            lines += ["## Test question coverage", "",
                      "All expected source ids exist in the corpus.", ""]

    lines += ["## Verdict", "",
              "PASSED - the corpus is ready for indexing."
              if ok else
              "NOT PASSED - fix the warnings above, then rebuild the index "
              "(python scripts/build_index.py).", ""]

    report = "\n".join(lines)
    reports_dir = resolve_path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = reports_dir / "corpus_inventory.md"
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
