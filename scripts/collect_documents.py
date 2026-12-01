#!/usr/bin/env python3
"""Collect official documents into the corpus (DATA_COLLECTION_GUIDE.md).

Downloads one official page or PDF and registers it in data/metadata.csv
with a duplicate check (content hash) and an auto document id.

Examples:
    python scripts/collect_documents.py \
        --url https://dgip.gov.pk/passport/ordinary-passport.php \
        --category passports \
        --title "DGI&P - Ordinary Passport Fee and Processing Times" \
        --source-name "DGI&P Official Website"

    python scripts/collect_documents.py --suggestions   # see good URLs

Only download pages you are allowed to download (public official pages);
the script sets a polite user-agent and a 30 s timeout.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pathlib import Path
from typing import Optional

from src.config import PROJECT_ROOT, resolve_path

CATEGORY_DIRS = {
    "passports": "passports",
    "nadra": "nadra",
    "driving_licence": "driving_licence",
    "fbr": "fbr",
}
ID_PREFIXES = {
    "passports": "PASS",
    "nadra": "NADRA",
    "driving_licence": "DL",
    "fbr": "FBR",
}
METADATA_COLUMNS = [
    "document_id", "title", "source_name", "source_url", "category",
    "collection_date", "publication_date", "last_updated_date",
    "local_file_path", "document_type", "content_hash", "section", "notes",
]

SUGGESTIONS = {
    "passports": [
        ("https://dgip.gov.pk/passport/ordinary-passport.php",
         "Ordinary passport: requirements and fee table"),
        ("https://dgip.gov.pk/eServices/epassport.php", "e-Passport information"),
        ("https://passport.gov.pk", "Online passport application portal"),
    ],
    "nadra": [
        ("https://www.nadra.gov.pk/who-we-are/services", "NADRA services overview"),
        ("https://www.nadra.gov.pk/how-to/snic", "How to get a Smart ID card"),
        ("https://id.nadra.gov.pk", "NADRA online portal (Pak Identity)"),
    ],
    "driving_licence": [
        ("https://dlims.punjab.gov.pk/fee_structure", "DLIMS fee structure"),
        ("https://dlims.punjab.gov.pk/howitworks", "DLIMS how it works"),
        ("https://dlims.punjab.gov.pk/faq", "DLIMS FAQ"),
    ],
    "fbr": [
        ("https://www.fbr.gov.pk/RegisterForIncomeTax", "Register for income tax (NTN)"),
        ("https://iris.fbr.gov.pk", "IRIS portal"),
        ("https://www.fbr.gov.pk/FileIncomeTaxReturn", "Filing income tax return"),
    ],
}

USER_AGENT = "Mozilla/5.0 (AskAgent student project; educational corpus)"


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def next_document_id(category: str, metadata_path: Path) -> str:
    prefix = ID_PREFIXES.get(category, category[:4].upper())
    existing = set()
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                doc_id = row.get("document_id", "")
                if doc_id.startswith(prefix):
                    existing.add(doc_id)
    number = 1
    while f"{prefix}-{number:02d}" in existing:
        number += 1
    return f"{prefix}-{number:02d}"


def append_metadata(metadata_path: Path, row: dict) -> None:
    is_new = not metadata_path.exists()
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def content_hash_exists(metadata_path: Path, content_hash: str) -> bool:
    if not metadata_path.exists():
        return False
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("content_hash") == content_hash:
                return True
    return False


def slugify(text: str, max_len: int = 50) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return slug[:max_len] or "document"


def collect_from_url(url: str, category: str, title: str, source_name: str,
                     publication_date: str, notes: str,
                     output_name: Optional[str]) -> int:
    import requests

    raw_dir = resolve_path("data/raw_documents") / CATEGORY_DIRS[category]
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = resolve_path("data/metadata.csv")

    print(f"Downloading: {url}")
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    response.raise_for_status()
    data = response.content
    content_hash = sha256_of(data)

    if content_hash_exists(metadata_path, content_hash):
        print("SKIP: identical content is already registered in metadata.csv "
              "(duplicate detection).")
        return 0

    content_type = response.headers.get("Content-Type", "")
    if "pdf" in content_type.lower() or url.lower().endswith(".pdf"):
        suffix = ".pdf"
        document_type = "pdf"
    else:
        suffix = ".html"
        document_type = "web_page"

    doc_id = next_document_id(category, metadata_path)
    filename = output_name or f"{doc_id}_{slugify(title)}{suffix}"
    target = raw_dir / filename
    target.write_bytes(data)

    today = __import__("time").strftime("%Y-%m-%d")
    append_metadata(metadata_path, {
        "document_id": doc_id,
        "title": title,
        "source_name": source_name,
        "source_url": url,
        "category": category,
        "collection_date": today,
        "publication_date": publication_date,
        "last_updated_date": "",
        "local_file_path": str(target.relative_to(PROJECT_ROOT)),
        "document_type": document_type,
        "content_hash": content_hash,
        "section": "",
        "notes": notes,
    })
    print(f"Saved: {target}")
    print(f"Registered as {doc_id} in data/metadata.csv")
    return 0


def register_local_file(file_path: str, category: str, title: str,
                        source_name: str, source_url: str,
                        publication_date: str, notes: str) -> int:
    """Register a manually downloaded document (already in the right folder)."""
    metadata_path = resolve_path("data/metadata.csv")
    path = resolve_path(file_path)
    if not path.exists():
        print(f"File not found: {path}")
        return 1
    content_hash = sha256_of(path.read_bytes())
    if content_hash_exists(metadata_path, content_hash):
        print("SKIP: identical content already registered (duplicate).")
        return 0
    doc_id = next_document_id(category, metadata_path)
    today = __import__("time").strftime("%Y-%m-%d")
    append_metadata(metadata_path, {
        "document_id": doc_id,
        "title": title,
        "source_name": source_name,
        "source_url": source_url,
        "category": category,
        "collection_date": today,
        "publication_date": publication_date,
        "last_updated_date": "",
        "local_file_path": str(path.relative_to(PROJECT_ROOT)),
        "document_type": path.suffix.lstrip(".") or "unknown",
        "content_hash": content_hash,
        "section": "",
        "notes": notes,
    })
    print(f"Registered as {doc_id}: {path}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", help="official page/PDF URL to download")
    parser.add_argument("--register-file", help="register an already downloaded file")
    parser.add_argument("--category", required=True,
                        choices=list(CATEGORY_DIRS.keys()))
    parser.add_argument("--title", required=True)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--source-url", default="", help="for --register-file")
    parser.add_argument("--publication-date", default="")
    parser.add_argument("--notes", default="")
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--suggestions", action="store_true",
                        help="list suggested official URLs per category")
    args = parser.parse_args(argv)

    if args.suggestions:
        for category, entries in SUGGESTIONS.items():
            print(f"\n== {category} ==")
            for url, what in entries:
                print(f"  {url}\n      -> {what}")
        return 0

    if args.url:
        return collect_from_url(
            args.url, args.category, args.title, args.source_name,
            args.publication_date, args.notes, args.output_name,
        )
    if args.register_file:
        return register_local_file(
            args.register_file, args.category, args.title, args.source_name,
            args.source_url, args.publication_date, args.notes,
        )
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
