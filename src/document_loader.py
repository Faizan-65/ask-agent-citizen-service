"""Load raw government documents (PDF / HTML / TXT / MD) with metadata.

The corpus inventory lives in ``data/metadata.csv``. Every row must carry
the columns required by the assignment (title, source, date, ...). This
module reads the CSV, opens each file, extracts text page by page, and
reports - but never silently skips - failures (scanned PDFs, missing files).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from src.config import resolve_path
from src.logging_config import get_logger

logger = get_logger("documents")

REQUIRED_COLUMNS = [
    "document_id",
    "title",
    "source_name",
    "source_url",
    "category",
    "collection_date",
    "local_file_path",
    "document_type",
]

OPTIONAL_COLUMNS = ["publication_date", "last_updated_date", "section", "notes"]


@dataclass
class DocumentRecord:
    """One loaded document with page-level text."""

    document_id: str
    title: str
    source_name: str
    source_url: str
    category: str
    collection_date: str
    document_type: str
    local_file_path: str
    publication_date: str = ""
    last_updated_date: str = ""
    section: str = ""
    notes: str = ""
    page_texts: List[Tuple[int, str]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(text for _, text in self.page_texts if text.strip())

    def metadata_dict(self) -> Dict[str, str]:
        return {
            "document_id": self.document_id,
            "title": self.title,
            "source_name": self.source_name,
            "source_url": self.source_url,
            "category": self.category,
            "collection_date": self.collection_date,
            "document_type": self.document_type,
            "local_file_path": self.local_file_path,
            "publication_date": self.publication_date,
            "last_updated_date": self.last_updated_date,
        }


def load_metadata_csv(csv_path: str | Path) -> Tuple[List[Dict[str, str]], List[str]]:
    """Read and validate the corpus inventory CSV.

    Returns (rows, problems). Raises ValueError only if the file itself is
    missing or the header is wrong - per-row problems are returned instead.
    """
    path = resolve_path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Corpus metadata file not found: {path}\n"
            "Create data/metadata.csv (see DATA_COLLECTION_GUIDE.md, Part 7)."
        )
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            raise ValueError(
                f"data/metadata.csv is missing required columns: {missing}. "
                f"Found columns: {header}. See DATA_COLLECTION_GUIDE.md."
            )
        rows: List[Dict[str, str]] = []
        problems: List[str] = []
        seen_ids: set = set()
        for line_no, row in enumerate(reader, start=2):
            doc_id = (row.get("document_id") or "").strip()
            if not doc_id:
                problems.append(f"line {line_no}: empty document_id - row skipped")
                continue
            if doc_id in seen_ids:
                problems.append(f"line {line_no}: duplicate document_id '{doc_id}'")
                continue
            seen_ids.add(doc_id)
            rows.append({k: (v or "").strip() for k, v in row.items()})
    return rows, problems


def _load_pdf(path: Path) -> List[Tuple[int, str]]:
    import fitz  # PyMuPDF

    pages: List[Tuple[int, str]] = []
    with fitz.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            pages.append((page_no, page.get_text("text")))
    return pages


def _load_html(path: Path) -> Tuple[str, str]:
    from bs4 import BeautifulSoup

    raw = path.read_bytes()
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    text = soup.get_text("\n")
    return title, text


def load_document(row: Dict[str, str]) -> Tuple[DocumentRecord, str]:
    """Load one document described by a metadata row.

    Returns (record, warning). ``warning`` is '' on success.
    Raises FileNotFoundError / ValueError with clear messages for bad rows.
    """
    path = resolve_path(row["local_file_path"])
    if not path.exists():
        raise FileNotFoundError(f"File listed in metadata.csv does not exist: {path}")

    suffix = path.suffix.lower()
    record = DocumentRecord(
        document_id=row["document_id"],
        title=row.get("title") or path.stem,
        source_name=row.get("source_name", ""),
        source_url=row.get("source_url", ""),
        category=row.get("category", ""),
        collection_date=row.get("collection_date", ""),
        document_type=row.get("document_type", suffix.lstrip(".")),
        local_file_path=row["local_file_path"],
        publication_date=row.get("publication_date", ""),
        last_updated_date=row.get("last_updated_date", ""),
        section=row.get("section", ""),
        notes=row.get("notes", ""),
    )
    warning = ""

    if suffix == ".pdf":
        record.page_texts = _load_pdf(path)
    elif suffix in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="replace")
        record.page_texts = [(1, text)]
    elif suffix in (".html", ".htm"):
        html_title, text = _load_html(path)
        record.page_texts = [(1, text)]
        if html_title and (not row.get("title") or record.title == path.stem):
            record.title = html_title
    else:
        raise ValueError(
            f"Unsupported document type '{suffix}' for {path}. "
            "Supported: .pdf .txt .md .html .htm"
        )

    if not record.text.strip():
        warning = (
            f"{record.document_id}: no extractable text (likely a scanned "
            "PDF). See DATA_COLLECTION_GUIDE.md, 'Scanned PDFs'."
        )
    return record, warning


def load_corpus(
    csv_path: str | Path,
) -> Tuple[List[DocumentRecord], List[Dict[str, str]], List[str]]:
    """Load the full corpus.

    Returns:
        records: successfully loaded documents
        failures: [{document_id, file, reason}, ...]
        problems: CSV-level problems (duplicate ids, empty rows, ...)
    """
    rows, problems = load_metadata_csv(csv_path)
    records: List[DocumentRecord] = []
    failures: List[Dict[str, str]] = []
    for row in rows:
        try:
            record, warning = load_document(row)
            records.append(record)
            if warning:
                problems.append(warning)
        except (FileNotFoundError, ValueError) as exc:
            failures.append(
                {
                    "document_id": row.get("document_id", "?"),
                    "file": row.get("local_file_path", "?"),
                    "reason": str(exc),
                }
            )
            logger.warning("Skipping document: %s", exc)
    logger.info(
        "Corpus loaded: %d documents OK, %d failed, %d CSV problems",
        len(records), len(failures), len(problems),
    )
    return records, failures, problems
