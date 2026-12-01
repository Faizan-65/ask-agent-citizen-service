"""Tests for document loading (PDF/HTML/TXT/MD + metadata CSV)."""
import csv

import pytest

from src.document_loader import load_corpus, load_metadata_csv


def _write_csv(path, rows):
    columns = ["document_id", "title", "source_name", "source_url", "category",
               "collection_date", "local_file_path", "document_type"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_load_txt_and_md(tmp_path):
    (tmp_path / "a.txt").write_text("Passport fee is Rs 9000.", encoding="utf-8")
    (tmp_path / "b.md").write_text("# DLIMS\nFee structure table.", encoding="utf-8")
    csv_path = tmp_path / "metadata.csv"
    _write_csv(csv_path, [
        {"document_id": "PASS-01", "title": "Passport fees",
         "source_name": "DGI&P", "source_url": "https://dgip.gov.pk",
         "category": "passports", "collection_date": "2026-11-27",
         "local_file_path": str(tmp_path / "a.txt"), "document_type": "txt"},
        {"document_id": "DL-01", "title": "DLIMS",
         "source_name": "DLIMS", "source_url": "https://dlims.punjab.gov.pk",
         "category": "driving_licence", "collection_date": "2026-11-27",
         "local_file_path": str(tmp_path / "b.md"), "document_type": "md"},
    ])
    records, failures, problems = load_corpus(csv_path)
    assert len(records) == 2 and not failures
    assert records[0].document_id == "PASS-01"
    assert "Rs 9000" in records[0].text


def test_load_html_extracts_text(tmp_path):
    html = "<html><head><title>Fees</title></head><body><h1>Fee Table</h1>" \
           "<script>ignore()</script><p>Normal Rs 9000</p></body></html>"
    (tmp_path / "page.html").write_text(html, encoding="utf-8")
    csv_path = tmp_path / "metadata.csv"
    _write_csv(csv_path, [{
        "document_id": "PASS-02", "title": "", "source_name": "DGI&P",
        "source_url": "https://dgip.gov.pk", "category": "passports",
        "collection_date": "2026-11-27",
        "local_file_path": str(tmp_path / "page.html"), "document_type": "html",
    }])
    records, failures, problems = load_corpus(csv_path)
    assert len(records) == 1
    assert "Rs 9000" in records[0].text
    assert records[0].title == "Fees"  # filled from <title> when missing


def test_missing_file_is_reported_not_crash(tmp_path):
    csv_path = tmp_path / "metadata.csv"
    _write_csv(csv_path, [{
        "document_id": "X-01", "title": "Ghost", "source_name": "s",
        "source_url": "u", "category": "c", "collection_date": "2026-11-27",
        "local_file_path": str(tmp_path / "missing.pdf"),
        "document_type": "pdf",
    }])
    records, failures, problems = load_corpus(csv_path)
    assert not records and len(failures) == 1
    assert "does not exist" in failures[0]["reason"]


def test_scanned_pdf_reported(tmp_path):
    import fitz

    doc = fitz.open()
    page = doc.new_page()  # empty page: no text layer
    doc.save(tmp_path / "scan.pdf")
    doc.close()
    csv_path = tmp_path / "metadata.csv"
    _write_csv(csv_path, [{
        "document_id": "SCAN-01", "title": "Scanned", "source_name": "s",
        "source_url": "u", "category": "c", "collection_date": "2026-11-27",
        "local_file_path": str(tmp_path / "scan.pdf"), "document_type": "pdf",
    }])
    records, failures, problems = load_corpus(csv_path)
    assert len(records) == 1  # loads but warns
    assert any("no extractable text" in p for p in problems)


def test_missing_required_column_raises(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("document_id,title\nX-01,Only two columns\n",
                        encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_metadata_csv(csv_path)
    assert "missing required columns" in str(excinfo.value)


def test_duplicate_document_ids_flagged(tmp_path):
    (tmp_path / "a.txt").write_text("same", encoding="utf-8")
    (tmp_path / "b.txt").write_text("other", encoding="utf-8")
    csv_path = tmp_path / "metadata.csv"
    row = {"title": "t", "source_name": "s", "source_url": "u",
           "category": "c", "collection_date": "2026-11-27",
           "document_type": "txt"}
    _write_csv(csv_path, [
        {**row, "document_id": "DUP-01", "local_file_path": str(tmp_path / "a.txt")},
        {**row, "document_id": "DUP-01", "local_file_path": str(tmp_path / "b.txt")},
    ])
    _rows, problems = load_metadata_csv(csv_path)
    assert any("duplicate document_id" in p for p in problems)
