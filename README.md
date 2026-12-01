# Pakistan Citizen Services Assistant — AskAgent

**CS5004 Advanced Generative AI (Fall 2026) — Group Project, Option 1 (AskAgent), Track 3 (Citizen Services Guide), paper extension: Corrective RAG (Yan et al., 2024).**

An agentic RAG question-answering assistant for official Pakistani government
information: **passports (DGI&P)**, **NADRA CNIC cards**, **Punjab driving
licences (DLIMS)** and **FBR tax registration (NTN)** — with two deterministic
tools (fee calculator, processing-date calculator) and a Corrective RAG
research extension that grades retrieval quality before answering.

> **Start with [RUN_GUIDE.md](RUN_GUIDE.md)** — it explains every step from
> installing Python to submitting the final ZIP, in simple English.

---

## What this project does

1. **RAG pipeline (Part A)** — collects official documents, splits them into
   ~300-token chunks with overlap, embeds them with `all-MiniLM-L6-v2`
   (CPU), stores them in a local **FAISS** index, retrieves the top 3–5
   chunks, and writes answers that **cite sources as [1], [2]** — or honestly
   says the information is not in the documents.
2. **Four agents in LangGraph (Part B)** — a **Router** (documents / tool /
   both / out of scope), a **Retrieval Agent** (query rewriting + search), a
   **Tool Agent** (deterministic fee + processing-date calculators), and an
   **Answer + Verifier Agent** (cited answer → verification → at most 2
   retries with a refined query).
3. **Corrective RAG extension (Part C)** — following *Corrective Retrieval
   Augmented Generation* (Yan et al., arXiv:2401.15884): retrieved chunks are
   graded as correct / ambiguous / wrong; weak evidence triggers query
   rewriting and one corrective retrieval round. V3 = AskAgent + CRAG.
4. **Evaluation (Part D)** — **V1** (LLM alone) vs **V2** (AskAgent) vs
   **V3** (+ CRAG) on 30 test questions (18 document, 8 tool, 4
   unanswerable): Recall@5, tool accuracy, refusal accuracy, and
   correctness/faithfulness scored 1–5 by an LLM judge (validated manually
   on 10 questions), with comparison tables, bar charts and 3 analysed
   failure cases.
5. **Streamlit app** — chat interface with agent-activity trace, source
   panel, both calculators, and an evaluation dashboard.

## Quick start (2 commands, after the one-time setup in RUN_GUIDE.md)

```bash
python scripts/build_index.py        # build the vector database
streamlit run app.py                 # open the chat interface
```

## Project structure

```
CitizenServicesAgent/
├── app.py                     # Streamlit interface
├── config/                    # settings.yaml, fee tables, service rules,
│                              # evaluation config (all human-editable)
├── data/
│   ├── raw_documents/         # official corpus (passports/ nadra/ driving_licence/ fbr/)
│   ├── metadata.csv           # corpus inventory: title, source, URL, dates, hash
│   └── test_questions.json    # 30 test questions with reference answers
├── src/                       # pipeline + four agents + CRAG (see src/__init__.py)
├── evaluation/                # V1/V2/V3 runner, judge, metrics, resume-safe store
├── scripts/                   # collect, build index, validate, evaluate, charts
├── tests/                     # 77 automated tests (pytest -q)
├── docs/                      # architecture, workflow, CRAG, methodology, troubleshooting
├── reports/                   # generated charts + tables (gitignored)
├── vector_store/              # generated FAISS index (gitignored)
├── RUN_GUIDE.md               # ← the step-by-step beginner guide
├── PROJECT_REQUIREMENTS_AUDIT.md   # requirement → implementation traceability
├── ARCHITECTURE_AND_DESIGN_DECISIONS.md
├── DATA_COLLECTION_GUIDE.md
└── report/REPORT_TEMPLATE.md  # the ≤6-page report skeleton
```

## Free-resources compliance (assignment rule)

| Component | Choice | Cost |
|---|---|---|
| LLM | Gemini API free tier (`gemini-2.0-flash`), Groq and Ollama alternatives | Free |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, local CPU | Free |
| Vector DB | FAISS (CPU, local files) | Free |
| Interface | Streamlit (local) / Streamlit Community Cloud | Free |
| API keys | stored in `.env`, never in code; `.env.example` provided | — |

## Automated tests

```bash
python -m pytest -q        # 77 tests: chunking, FAISS, tools, agents,
                           # graph retries, CRAG, metrics, judge, store
python -m compileall src evaluation scripts tests
```

## Academic integrity

* No experimental numbers are invented anywhere in this repository; results
  appear only after you run the evaluation with your own API key.
* Fee/processing-time data carry their official source URL and verification
  status; entries that could not be verified are marked
  `needs_verification` and the tool says so.
* The Corrective RAG implementation is a documented simplification of the
  paper (see `docs/CORRECTIVE_RAG_IMPLEMENTATION.md`).
