# System Architecture

![Architecture](ARCHITECTURE_DIAGRAM.png)

## Layers

```
┌──────────────────────────────────────────────────────────────────┐
│ Interface layer     app.py (Streamlit): chat, calculators,        │
│                     evaluation dashboard, agent-activity trace    │
├──────────────────────────────────────────────────────────────────┤
│ Agent layer         src/graph.py: LangGraph state machine         │
│                     Router → Retrieval (+CRAG) → Tool →           │
│                     Answer+Verifier → Finalize (≤2 retries)       │
├───────────────────────────┬──────────────────────────────────────┤
│ Knowledge layer           │ Services layer                        │
│ src/document_loader.py    │ src/tools.py (deterministic)          │
│ src/document_cleaner.py   │ config/fee_tables.json                │
│ src/chunking.py           │ config/service_rules.json             │
│ src/embeddings.py (MiniLM)│                                       │
│ src/vector_store.py (FAISS)│                                      │
│ src/retrieval.py          │                                       │
├───────────────────────────┴──────────────────────────────────────┤
│ Model layer  src/llm_client.py: Gemini / Groq / Ollama / Null     │
│              disk cache · retries+backoff · timeouts              │
├──────────────────────────────────────────────────────────────────┤
│ Experiment layer  evaluation/: V1 baseline, V2/V3 runner, judge,  │
│                   metrics, resume-safe JSONL store, charts        │
└──────────────────────────────────────────────────────────────────┘
```

## Data flow of one question (V3)

1. `app.py` calls `AskAgentWorkflow.ask(question, version="v3")`.
2. **Router** classifies (LLM JSON, keyword fallback) → shared `AppState`.
3. **Retrieval**: query rewrite → FAISS top-5 → **CRAG** grades chunks
   (correct/ambiguous/wrong by cosine thresholds); weak evidence triggers
   query rewrite + one corrective retrieval; merged evidence re-ranked.
4. **Tool** (if routed): arguments extracted from the question; the two
   deterministic calculators run; `unavailable` is a legal result.
5. **Answer**: prompt contains ONLY the numbered chunks + tool outputs;
   the LLM must cite `[1]`, `[2]` and refuse otherwise.
6. **Verifier**: LLM verdict + deterministic checks (citation ranges,
   tool numbers present in answer). Unsupported → back to step 3 with the
   verifier's `retry_hint`; hard cap 2 retries (assignment).
7. **Finalize**: `FinalResult` (answer, sources, trace, retries, CRAG
   actions, errors) → UI or evaluation record.

## Key design properties

* **Graceful degradation**: no API key → keyword router + extractive
  answers; missing index → build instructions, not a crash; quota errors →
  cached/fallback responses.
* **Separation of verification**: CRAG checks *retrieval quality*;
  the Verifier checks *answer support*. Two different responsibilities
  (master prompt §9).
* **Everything inspectable**: every run keeps a per-node `TraceStep` log
  shown in the UI and stored in experiment records.
* **Reproducibility**: single `config/settings.yaml`; the judge runs at
  temperature 0; embeddings deterministic per model version.

## Module map (src/)

| Module | Responsibility |
|---|---|
| `config.py` | typed settings from YAML + env overrides |
| `schemas.py` | Pydantic contracts shared by agents |
| `llm_client.py` | providers, cache, retry/backoff, exceptions |
| `document_loader.py` | PDF/HTML/TXT/MD → page-level text + metadata |
| `document_cleaner.py` | whitespace + repeated header/footer removal |
| `chunking.py` | ~300-token chunks, overlap, page tracking |
| `embeddings.py` | MiniLM (CPU) + offline hashing fallback |
| `vector_store.py` | FAISS build/search/save/load/dedup/integrity |
| `retrieval.py` | query → top-k scored chunks |
| `citations.py` | [1][2] formatting, validation, refusal markers |
| `prompts.py` | every prompt in one place |
| `router_agent.py` / `retrieval_agent.py` / `tool_agent.py` / `answer_verifier_agent.py` | the four agents |
| `corrective_rag.py` | CRAG grader + corrective loop |
| `graph.py` | LangGraph wiring + FinalResult |
| `tools.py` | fee + processing-date calculators |
