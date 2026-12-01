# TESTING REPORT

**Build environment:** Linux sandbox, Python 3.12.16, CPU-only (2 vCPU,
4 GB RAM) — the same profile as a normal student laptop (no NVIDIA GPU
involved anywhere). Build date: 2026-11-27.
**Project:** Pakistan Citizen Services Assistant (AskAgent), v1.0.0.

## 1. Test status categories used here

* **Unit tested** — automated pytest, fully offline (hashing embedder +
  FakeLLM; no API quota consumed).
* **Integration tested (mocks)** — components wired together with a
  scripted LLM inside tests.
* **Executed in build environment** — actually run end-to-end during the
  build; outputs inspected.
* **Live-API tested** — **NOT done**: the build environment has no Gemini
  key. Nothing below claims a live Gemini call succeeded.
* **Not tested / requires user data** — explicitly listed in §6.

## 2. Automated test suite — PASSED

```
python -m compileall src evaluation scripts tests   → OK (no output = clean)
python -m pytest -q                                 → 77 passed, 1 warning
```

(The single warning is pytest noticing the Pydantic model name
`TestQuestion`; `__test__ = False` is set and it is cosmetic.)

Coverage by area (test file → what it proves):

| Test file | Tests | Proves |
|---|---|---|
| `tests/test_document_loader.py` | 6 | PDF/HTML/TXT/MD loading, metadata CSV validation, missing-file and scanned-PDF handling, duplicate-id detection |
| `tests/test_chunking.py` | 6 | ~300-token chunks, overlap between consecutive chunks, metadata + page tracking, tiny-tail merging |
| `tests/test_embeddings.py` | 4 | offline hashing backend: deterministic, normalised, discriminative |
| `tests/test_vector_store.py` | 6 | FAISS build/search ordering, within-batch dedup, save/load round-trip, embedder-mismatch warning, missing-file error, integrity tamper detection |
| `tests/test_retrieval.py` | 6 | top-k with metadata, empty-store error, citation formatting/validation, refusal markers, source list |
| `tests/test_tools.py` | 14 | fee lookups (verified/unavailable/unknown-category/unknown-option), official processing dates (21 wd → 2026-12-30; 5 wd → 2026-12-07), user estimates, working/calendar-day arithmetic, date parsing |
| `tests/test_agents.py` | 9 | keyword routing (docs/tool/out-of-scope), LLM routing honoured, argument extraction, both tools end-to-end |
| `tests/test_graph.py` | 9 | full V2/V3 flows, polite decline, tool execution inside the graph, verifier retry (1) and hard cap (2), CRAG actions recorded, offline extractive mode |
| `tests/test_corrective_rag.py` | 5 | grading thresholds, corrective round on WRONG evidence, round cap, deterministic rewrite fallback |
| `tests/test_evaluation.py` | 10 | Recall@k (hit/miss/cutoff), tool-output matching, refusal accuracy, summary math, resume-safe store, judge parsing/clamping |

## 3. Executed in the build environment (real components)

| Check | Command | Result |
|---|---|---|
| Dependency install | `pip install ...` (torch CPU 2.15.0, faiss-cpu 1.16.0, langgraph, streamlit, sentence-transformers, google-genai, pymupdf, bs4, graphviz, ...) | OK; all imports verified |
| **Real document collection** | `scripts/collect_documents.py` against official sites | 6 pages downloaded and registered (DGI&P ×2, DLIMS ×2 after dedup, FBR ×1, +1 DLIMS about page); duplicate detection **fired twice in real life** (identical FBR shell HTML skipped; DLIMS FAQ duplicate of how-it-works removed) |
| **Real FAISS build** | `python scripts/build_index.py` | 8 documents → 36 chunks (MiniLM, CPU ~10 s), integrity check passed; an earlier duplicate-chunk bug was found by the integrity check and fixed |
| **Corpus validation** | `scripts/validate_corpus.py` | inventory produced; correct verdict "not passed (≥30)" while the corpus is intentionally small |
| **Offline end-to-end runs** | `AskAgentWorkflow.ask(...)` without any API key | fee question → `fee_calculator ok → Rs 15,000` + cited official excerpt; V3 date question → `processing_date_calculator ok → 30 December 2026` (matches the test set's expected output); out-of-scope question → polite decline |
| **Evaluation pipeline** | `scripts/run_evaluation.py --run-id run_0000_SMOKE_OFFLINE --limit 4 --no-judge` | V1/V2/V3 all executed; summary.json + comparison.csv written; Recall@5 = 1.0 and tool accuracy = 1.0 for V2/V3 on those questions; baseline N/A handling verified |
| **Charts** | `scripts/generate_reports.py run_0000_SMOKE_OFFLINE` | 3 PNG charts written |
| **Streamlit startup** | `streamlit run app.py --server.headless true --port 8599` | HTTP 200 + `/_stcore/health` → `ok` |
| **Diagrams** | `scripts/generate_graph_image.py`, `scripts/generate_architecture_diagram.py` | LangGraph PNG (rendered via graphviz dot after `draw_png` needed pygraphviz), architecture PNG, Mermaid source; both inspected visually |

The smoke evaluation run is kept (clearly named `run_0000_SMOKE_OFFLINE`,
summary records `llm_provider: none`) as evidence the pipeline executes —
**these are NOT experiment results** and must not be quoted in the report.

## 4. Live-API testing — NOT performed (no key in the build environment)

Consequently the following remain **unverified** here and are exercised by
the user: live Gemini routing/rewriting/answer/verifier prompts, judge
quality, Groq/Ollama fallback paths (code-reviewed + interface-tested
only), and any real 30-question experiment. Command for the user:

```
python -c "from src.config import get_settings; from src.llm_client import make_llm; print(make_llm(get_settings()).describe())"
python scripts/run_evaluation.py --versions v1,v2,v3
```

## 5. Defects found and fixed during testing

1. Scripts run as files could not import `src` → added project-root
   bootstrap to all scripts (caught by first collection run).
2. Abstract `model_name` property made `GeminiLLM` uninstantiable →
   converted to a class attribute (caught by the offline smoke run).
3. `VectorStore.add` missed within-batch duplicates → hash set updated
   inside the loop (caught by the real FAISS build integrity check).
4. Chunker produced oversized units (character-based sentence packing) →
   oversized units now split at the token target (caught by chunk tests).
5. Out-of-scope decline path ended without a `FinalResult` → decline node
   finalises directly (caught by graph test).
6. Verifier retry counter never incremented → counted on re-entry to
   retrieval (caught by graph retry tests).
7. V1 tool/recall metrics showed 0.0 instead of N/A → supports-flags
   (caught in the smoke summary review).
8. LangGraph `draw_png` needs pygraphviz → DOT fallback via system
   graphviz (caught during diagram generation).
9. Architecture diagram DOT used `margin` in inches → near-blank giant
   render; fixed and re-inspected.
10. HTML `<title>` fallback never applied (stem won) → fixed (caught by
    loader test).

## 6. Explicitly untested / pending user data

* 30+ document corpus behaviour (validator enforces; user collects).
* Live provider behaviour (§4).
* Streamlit Community Cloud deployment (documented, needs the group's
  GitHub account).
* Presentation/demos (human tasks).
