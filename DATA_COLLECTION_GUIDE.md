# Data Collection Guide — Building the Official Corpus

**Goal:** at least **30 official documents** (assignment Part A) with title,
source and date for each, spread over the four Track-3 authorities.

Current shipped state: **8 documents** (6 downloaded directly from official
websites during the build + 2 clearly-marked SAMPLE files that exist only so
the pipeline can run before you collect the real NADRA pages). The corpus
validator counts everything and tells you what is missing.

---

## 1. The four authorities and where to look

| Authority | Website | What to collect |
|---|---|---|
| Passports — DGI&P | <https://dgip.gov.pk> and <https://passport.gov.pk> | fee tables, requirements, e-passport pages, FAQ, passport offices list, urgent/fast-track service pages |
| NADRA | <https://www.nadra.gov.pk>, portal <https://id.nadra.gov.pk> | SNIC new/renewal/modification pages, CRC (B-Form), overseas Pakistanis, fee schedules, Pak-ID app pages |
| Driving licences — DLIMS Punjab | <https://dlims.punjab.gov.pk> | fee structure, how-it-works, FAQ, downloads (forms), learner licence pages |
| Tax — FBR | <https://www.fbr.gov.pk>, IRIS <https://iris.fbr.gov.pk> | "Register for Income Tax", income tax basics, filing guides, Active Taxpayer List page |

`python scripts/collect_documents.py --suggestions` prints this list with
starting URLs.

## 2. The fast way: let the collector register pages for you

```bash
python scripts/collect_documents.py \
    --url https://dgip.gov.pk/passport/ordinary-passport.php \
    --category passports \
    --title "DGI&P - Ordinary Passport Requirements, Fee Table and Processing Times" \
    --source-name "DGI&P Official Website"
```

* The page is saved into `data/raw_documents/passports/` (PDFs as `.pdf`,
  web pages as `.html`).
* A row is appended to `data/metadata.csv` with an automatic id
  (`PASS-03`, `NADRA-04`, ...), today's date, and a **content hash**.
* Identical content is **skipped automatically** (duplicate detection) —
  this really happens: several FBR pages serve the same shell HTML.
* Categories: `passports`, `nadra`, `driving_licence`, `fbr`.

Already downloaded a file manually? Register it:

```bash
python scripts/collect_documents.py \
    --register-file data/raw_documents/nadra/mypage.html \
    --category nadra \
    --title "NADRA - How to apply for a Smart CNIC" \
    --source-name "NADRA official website" \
    --source-url https://www.nadra.gov.pk/how-to/snic
```

Only download pages you are allowed to download (public official pages).
The collector uses a polite user-agent and a 30-second timeout.

## 3. The manual way (browser)

1. Open the official page in your browser.
2. `Ctrl+S` → save as **"Webpage, HTML Only"** (or download the PDF link).
3. Move the file into the matching folder:
   `data/raw_documents/passports/ | nadra/ | driving_licence/ | fbr/`
4. Register it with `--register-file` (section 2) so metadata stays complete.
5. Use meaningful filenames, e.g.
   `nadra_snic_new_how_to_apply.html`, `dlims_fee_structure_2026.pdf`.

## 4. What makes a document "official" (verification checklist)

* The domain ends in `.gov.pk` (or the site is the authority's own portal).
* The page shows the authority's name/logo and (ideally) a last-updated date.
* Fee figures are cross-checked against the page's own fee table — never
  against news articles or blogs.
* Record in `metadata.csv`: `publication_date` / `last_updated_date` when
  shown, and always `collection_date` (the collector fills it for you).

## 5. Metadata rules

`data/metadata.csv` columns (collector maintains them):

```
document_id, title, source_name, source_url, category, collection_date,
publication_date, last_updated_date, local_file_path, document_type,
content_hash, section, notes
```

* `document_id` is unique (`PASS-01`, `NADRA-02`, `DL-01`, `FBR-01`, ...).
* Never edit a downloaded file's text — collect a fresh copy instead.
* The `content_hash` column is what duplicate detection uses.

## 6. Scanned PDFs (no text layer)

If `scripts/validate_corpus.py` reports *"no extractable text (likely a
scanned PDF)"*, the page is an image and the pipeline cannot read it.
Options, easiest first: find an HTML version of the same information; use
the authority's downloadable PDF (usually has a text layer); or run OCR
yourself (outside project scope) and save the resulting `.txt`.

## 7. NADRA specifically (why SAMPLE files exist)

`nadra.gov.pk` blocked automated downloads from the build environment
(HTTP 403) and its fee page timed out. Two SAMPLE markdown files were
added under `data/raw_documents/nadra/` with a giant warning header. They
exist **only** so the pipeline can run end-to-end today.

**Your tasks:** open nadra.gov.pk in a browser, save the real SNIC / CRC /
fee pages, replace the SAMPLE files (delete them), register the new pages,
rebuild the index, and update `expected_source_doc_ids` in
`data/test_questions.json` if your ids differ. The corpus validator lists
every id your test questions expect but cannot find.

## 8. Updating the fee and processing tables

`config/fee_tables.json` and `config/service_rules.json` power the two
tools. Current verification status per entry is stored inside the files:

* `verified_official_site` — copied from the official page listed in
  `source_url` (passport fees and times, DLIMS fees, FBR free
  registration).
* `needs_verification` — widely reported figures (NADRA 750/1,500/2,500)
  that you must confirm on the official site, then update the status.
* `unavailable_not_published` — honestly empty (CRC fee, NADRA/DLIMS
  durations). The tool answers "unavailable" for these.

When you verify a figure: change the number, set the status, update
`effective_date` and `collected_date`, keep the official `source_url`.
Then update the matching `expected_tool_output` in
`data/test_questions.json` if the number changed.

## 9. Recommended target list (to reach 30+)

* Passports: 8 documents (requirements, fees, e-passport, fast-track,
  offices, FAQ, online portal, lost/damaged passports).
* NADRA: 9 documents (SNIC new, renewal, modification, CRC, overseas,
  fee schedule, Pak-ID portal, NRC list, documents required).
* DLIMS: 7 documents (fee structure, how-it-works, FAQ, learner licence,
  international licence, downloads/forms, e-license).
* FBR: 6 documents (registration, IRIS guide, income tax basics, return
  filing, ATL, taxpayer rights).

## 10. After collecting: the three commands

```bash
python scripts/validate_corpus.py     # inventory + duplicates + coverage
python scripts/build_index.py         # rebuild the vector database
python scripts/run_evaluation.py      # experiments use the new corpus
```

Aim for a validator verdict of **PASSED** (≥30 documents, no duplicates,
all test-question sources present) before running the final experiments
for your report.
