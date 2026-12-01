# PROJECT REQUIREMENTS AUDIT — Requirement Traceability Matrix

**Source of truth:** `Advanced GenAI_Project_Agentic_RAG.pdf` (CS5004, Fall 2026,
Dr. Maryam Bashir). Page numbers refer to the 4-page PDF.
**Project direction:** Option 1 AskAgent · Track 3 Citizen Services Guide ·
paper extension Corrective RAG (allowed: it is in the PDF's paper list, p.3).

Status legend:
**DONE** = implemented and automatically tested ·
**DONE-LIVE-PENDING** = implemented; live behaviour needs the user's API key
or collected documents ·
**USER-ACTION** = a task only the student group can do (collect documents,
run experiments, present) ·
**DOC** = delivered as documentation/template.

| ID | Requirement (PDF page) | Mandatory | Planned implementation | Source files | Verification | Status |
|----|------------------------|-----------|------------------------|--------------|--------------|--------|
| R01 | Register group + option in Google sheet by end of week 1 (p.1) | Mandatory | Outside code scope; link kept here for reference | — (link in PDF p.1) | Group action | USER-ACTION |
| R02 | Group of 3–4 students (p.1) | Mandatory | Report template has fields for all names/roll numbers | `report/REPORT_TEMPLATE.md` | Manual check | USER-ACTION |
| R03 | One member submits a single ZIP with code + report; all names/roll numbers in report (p.1) | Mandatory | ZIP packaging steps + report template placeholders; RUN_GUIDE Part 14 | `RUN_GUIDE.md`, `report/REPORT_TEMPLATE.md` | ZIP integrity check (RUN_GUIDE) | DONE (steps) + USER-ACTION (fill) |
| R04 | Every member presents; attendance carries marks (p.1, p.4) | Mandatory | Presentation checklist + backup-video advice in RUN_GUIDE Part 14 | `RUN_GUIDE.md` | Group action | DOC + USER-ACTION |
| R05 | Contribution statement per member in report (p.1) | Mandatory | Dedicated template section | `report/REPORT_TEMPLATE.md` | Manual check | DOC |
| R06 | AI-assistant use allowed for debugging; must be able to explain code (p.1) | Mandatory | Code is heavily commented; AGENT_WORKFLOW.md explains every node for the viva | `docs/AGENT_WORKFLOW.md`, docstrings | Viva preparation | DOC |
| R07 | Only free resources: free LLM APIs or Ollama, open-source embeddings, local vector DB (p.1) | Mandatory | Gemini free tier + Groq + Ollama fallbacks; MiniLM local; FAISS local | `src/llm_client.py`, `src/embeddings.py`, `src/vector_store.py` | Unit tests offline (no key needed) | DONE |
| R08 | Never put API keys in submitted code (p.1) | Mandatory | Keys read only from `.env` (gitignored); `.env.example` has placeholders | `.env.example`, `src/config.py` | grep for keys; tests run without keys | DONE |
| R09 | Choose one track: Track 3 corpus = official guides for passports, CNIC, driving licences, tax filing (p.2) | Mandatory | Four authority folders + collector + verified fee/processing tables | `data/raw_documents/*`, `scripts/collect_documents.py`, `config/fee_tables.json` | `scripts/validate_corpus.py` | DONE (system) + USER-ACTION (30+ docs) |
| R10 | Tools: fee calculator + processing-date calculator (p.2) | Mandatory | Deterministic Python tools; LLM never invents numbers; explicit `unavailable` status | `src/tools.py`, `src/tool_agent.py` | `tests/test_tools.py` (14 tests) | DONE |
| R11 | Part A: ≥30 documents with title, source, date (p.2) | Mandatory | Metadata CSV schema + collector + validator; 8 documents seeded (6 real downloads + 2 clearly-marked samples) | `data/metadata.csv`, `DATA_COLLECTION_GUIDE.md` | `validate_corpus.py` inventory | DONE (system) + USER-ACTION (reach 30) |
| R12 | Part A: chunks ~300 tokens with overlap (p.2) | Mandatory | Token-aware chunking, target 300 / overlap 50 (configurable), sentence-safe | `src/chunking.py`, `config/settings.yaml` | `tests/test_chunking.py` | DONE |
| R13 | Part A: embed with open-source model such as all-MiniLM-L6-v2 (p.2) | Mandatory | sentence-transformers MiniLM on CPU; offline hashing fallback for tests | `src/embeddings.py` | `tests/test_embeddings.py`; live index built (36 chunks) | DONE |
| R14 | Part A: store in FAISS or Chroma (p.2) | Mandatory | FAISS `IndexFlatIP` (cosine via normalisation), save/load/integrity/dedup | `src/vector_store.py`, `scripts/build_index.py` | `tests/test_vector_store.py`; real build passed | DONE |
| R15 | Part A: retrieve top 3–5 chunks (p.2) | Mandatory | `top_k: 5` config; retriever returns scored chunks with metadata | `src/retrieval.py` | `tests/test_retrieval.py` | DONE |
| R16 | Part A: answer cites sources as [1], [2] (p.2) | Mandatory | Numbered context blocks + citation instructions + citation validation | `src/citations.py`, `src/prompts.py` | `tests/test_retrieval.py::test_citations` | DONE |
| R17 | Part A: system must say so when context lacks the answer (p.2) | Mandatory | Refusal prompt rule + refusal detection + verifier treats refusals as supported | `src/answer_verifier_agent.py`, `src/citations.py` | Graph + metrics tests | DONE |
| R18 | Part A: 30 test questions, ≥8 tool, 4 unanswerable, with reference answers and sources (p.2) | Mandatory | Exactly 18 document / 8 tool / 4 unanswerable with expected answers, doc ids, tool outputs | `data/test_questions.json` | Distribution check in `evaluation/evaluate.py` | DONE |
| R19 | Part B: Router decides documents / tool / both / out-of-scope (politely declined) (p.2) | Mandatory | LLM router with strict JSON + deterministic keyword fallback + decline node | `src/router_agent.py`, `src/graph.py` | `tests/test_agents.py`, `tests/test_graph.py` | DONE |
| R20 | Part B: Retrieval Agent rewrites question into search query (p.2) | Mandatory | LLM rewrite with fallback to raw question; verifier hint reuse on retries | `src/retrieval_agent.py` | Graph tests | DONE |
| R21 | Part B: Tool Agent calls the two tools with arguments from the question (p.2) | Mandatory | Rule-based argument extraction + optional LLM JSON extraction; both tools callable | `src/tool_agent.py` | `tests/test_agents.py` | DONE |
| R22 | Part B: Answer + Verifier checks support; sends back for another search, at most 2 retries (p.2) | Mandatory | LLM verifier + heuristic checks; LangGraph retry loop with counter cap = 2 | `src/answer_verifier_agent.py`, `src/graph.py` | `test_v2_retry_cap_at_two` | DONE |
| R23 | Part B: include the LangGraph graph picture in the report (p.2) | Mandatory | `scripts/generate_graph_image.py` renders the compiled graph (draw_png → dot fallback → mermaid) | `docs/AGENT_WORKFLOW_DIAGRAM.png`, `docs/AGENT_WORKFLOW.mmd` | File generated and inspected | DONE |
| R24 | Part C: implement one paper from the list; simplified version acceptable (p.2–3) | Mandatory | Corrective RAG: grade chunks (thresholds / optional LLM grader), rewrite + re-query | `src/corrective_rag.py` | `tests/test_corrective_rag.py` | DONE |
| R25 | Part C: compare AskAgent with and without the extension (p.2) | Mandatory | V2 vs V3 runs through the same evaluation; per-version summaries | `evaluation/`, `scripts/run_evaluation.py` | Offline smoke run executed | DONE (system) + USER-ACTION (full run with key) |
| R26 | Part D: V1 LLM alone / V2 AskAgent / V3 AskAgent+paper (p.3) | Mandatory | `evaluation/baseline.py` (V1), workflow versions v2/v3 | `evaluation/baseline.py`, `src/graph.py` | Smoke run: all three executed | DONE (system) + USER-ACTION (key) |
| R27 | Part D: Recall@k — is the correct source retrieved? (p.3) | Mandatory | Recall@5 by document id or title-keyword match; N/A for V1 | `evaluation/metrics.py` | `tests/test_evaluation.py` | DONE |
| R28 | Part D: correctness + faithfulness 1–5 by LLM judge (p.3) | Mandatory | Judge with fixed rubrics, temperature 0, raw responses stored | `evaluation/judge.py`, `src/prompts.py` | `tests/test_evaluation.py` | DONE (live needs key) |
| R29 | Part D: check the judge yourself on 10 questions (p.3) | Mandatory | `scripts/validate_judge.py` builds a CSV sheet + computes agreement report | `scripts/validate_judge.py` | Script tested on smoke data | DONE (system) + USER-ACTION (human scores) |
| R30 | Part D: correct tool results (p.3) | Mandatory | Tool accuracy vs expected outputs (fee values, computed dates) | `evaluation/metrics.py` | Unit tests | DONE |
| R31 | Part D: correct "I don't know" on unanswerable questions (p.3) | Mandatory | Refusal-marker detection; refusal accuracy metric; V1 handled separately | `evaluation/metrics.py` | Unit tests | DONE |
| R32 | Part D: results in a table and a bar chart (p.3) | Mandatory | `comparison.csv` + `results_table.md` + 3 matplotlib bar charts | `evaluation/evaluate.py`, `scripts/generate_reports.py` | Charts generated on smoke run | DONE |
| R33 | Part D: explain 3 failure cases (p.3) | Mandatory | Automatic extraction of 3 lowest-judged answers with full context for analysis | `evaluation/evaluate.py::_write_failure_cases` | Smoke run exercised the code path | DONE (system) + USER-ACTION (write analysis) |
| R34 | Part E: report ≤6 pages: corpus, architecture, paper extension, results, failures, contributions (p.3) | Mandatory | Report template with exactly those sections + length guidance | `report/REPORT_TEMPLATE.md` | Manual | DOC |
| R35 | Resume-safe experiments / quota protection (master prompt §5, §11 — beyond PDF minimum) | Mandatory (user) | Immediate JSONL persistence per question, `--run-id` resume, LLM response cache, exponential backoff | `evaluation/result_store.py`, `src/llm_client.py` | `test_result_store_resume` | DONE |
| R36 | Beginner-operable documentation (master prompt §14) | Mandatory (user) | 15-part RUN_GUIDE with exact commands + expected outputs + troubleshooting | `RUN_GUIDE.md` | Cross-checked against scripts | DONE |
| R37 | Honest reporting — no invented results/citations (master prompt §17) | Mandatory | Every number in the repo traces to config tables with source URLs, or is marked pending | whole repo | TESTING_REPORT.md audit trail | DONE |

## Conflicts and interpretations (master prompt §2.10)

1. **Paper choice** — Corrective RAG is explicitly allowed (PDF p.3 paper
   list). No conflict.
2. **Question distribution** — the PDF says "at least 8 tool, 4
   unanswerable"; the master prompt proposed 18/8/4. The test set follows
   18/8/4 exactly (sum = 30).
3. **Chunk size** — PDF says "e.g. about 300 tokens with overlap"; we use
   300/50, counted with the MiniLM tokenizer when available (documented
   heuristic fallback: 1 token ≈ 1.3 words).
4. **NADRA fees** — nadra.gov.pk could not be fetched from the build
   environment (HTTP 403/408). Fee entries are seeded from widely reported
   2025 figures and marked `needs_verification`; the tool communicates this
   instead of presenting them as verified. This is the honest interpretation
   of "do not fabricate government rules".
5. **Report format** — the PDF fixes content and length (≤6 pages) but not a
   file format for Option 1 (unlike Option 2's IEEE format). The template is
   Markdown so it converts easily to PDF/Word.
