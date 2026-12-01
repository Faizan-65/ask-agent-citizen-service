"""Resume-safe experiment storage (master prompt section 11).

Every finished question is appended to ``results.jsonl`` immediately, so a
crashed or interrupted run never repeats completed API calls: the next run
with the same ``--run-id`` simply skips questions that already have records.
API failures go to ``errors.jsonl`` separately.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.config import ensure_dir, resolve_path
from src.logging_config import get_logger

logger = get_logger("result_store")


def create_run(results_dir: str | Path, run_id: Optional[str] = None) -> Tuple[str, Path]:
    """Create (or reuse) a run directory. Returns (run_id, run_dir)."""
    base = ensure_dir(results_dir)
    if run_id:
        run_dir = base / run_id
    else:
        run_id = time.strftime("run_%Y%m%d_%H%M%S")
        run_dir = base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_id, run_dir


class ResultStore:
    """Append-only JSONL store with in-memory index for fast resume checks."""

    def __init__(self, run_dir: str | Path):
        self.run_dir = resolve_path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.results_file = self.run_dir / "results.jsonl"
        self.errors_file = self.run_dir / "errors.jsonl"
        self._index: Dict[Tuple[str, str], Dict] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.results_file.exists():
            return
        with self.results_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    key = (record.get("version"), record.get("question_id"))
                    if key != (None, None):
                        self._index[key] = record
                except json.JSONDecodeError:
                    logger.warning("Skipping corrupt JSONL line in results.")

    def has(self, version: str, question_id: str) -> bool:
        return (version, question_id) in self._index

    def save(self, record: Dict) -> None:
        key = (record.get("version"), record.get("question_id"))
        with self.results_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._index[key] = record

    def update_judge(self, version: str, question_id: str, metric: str,
                     score: Dict) -> None:
        """Attach (or replace) a judge score to an existing record."""
        key = (version, question_id)
        record = self._index.get(key)
        if record is None:
            logger.warning("Cannot attach judge: record %s missing.", key)
            return
        record.setdefault("judge", {})[metric] = score
        # rewrite the file with the updated record set (safe, small files)
        tmp = self.results_file.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for stored in self._index.values():
                handle.write(json.dumps(stored, ensure_ascii=False) + "\n")
        tmp.replace(self.results_file)

    def all_records(self) -> List[Dict]:
        return list(self._index.values())

    def records_for(self, version: str) -> List[Dict]:
        return [r for (v, _), r in self._index.items() if v == version]

    def log_error(self, version: str, question_id: str, error: str) -> None:
        with self.errors_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "version": version,
                "question_id": question_id,
                "error": error,
            }, ensure_ascii=False) + "\n")

    def error_count(self) -> int:
        if not self.errors_file.exists():
            return 0
        return sum(1 for _ in self.errors_file.open("r", encoding="utf-8"))
