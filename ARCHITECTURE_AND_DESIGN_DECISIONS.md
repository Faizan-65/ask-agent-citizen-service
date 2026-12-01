# Architecture and Design Decisions

Written in simple English for beginners (master prompt §4). Every major
decision follows the same pattern: **what it is → what problem it solves →
why here → why chosen → alternatives → why not → mandatory?**

---

## 1. What problem are we solving?

Citizens in Pakistan ask the same questions over and over: *What does a
passport cost? Which documents do I need for a CNIC modification? When will
my licence card arrive? How do I register for tax?* The answers exist on
official websites, but they are spread across four authorities (DGI&P,
NADRA, DLIMS Punjab, FBR), written in formal language, and often hidden in
PDF tables. A plain chatbot answers from memory and **invents fees and
deadlines** — dangerous for exactly this kind of factual question.

**Our system answers only from collected official documents, cites them, and
computes fees/dates with deterministic tools.** When the answer is not in
the corpus, it says so.

## 2. Why is this application useful?

* **Correctness matters**: a wrong fee or deadline costs real time and money.
* **One entry point** for four separate government websites.
* **Honest refusals** are better than confident hallucinations.
* It is a realistic demo of production RAG: restricted corpus, verifiable
  answers, auditable sources.

## 3. Why is Agentic RAG suitable?

A single LLM call cannot: decide *whether* it needs documents, call a
calculator safely, and double-check its own answer. Splitting those jobs
into specialised agents (router / retriever / tool-user / verifier) makes
each step simple, testable, and explainable — which is exactly the
assignment's Part B design. The agents cooperate through one shared state
object, which LangGraph manages.

## 4. Why do we need LangGraph?

LangGraph gives us:
* an **explicit state machine** (nodes = agents, edges = decisions) instead
  of hidden `if/else` chains;
* **conditional edges** for the router's four outcomes and the verifier's
  retry loop;
* a **generated graph picture** for the report (assignment Part B);
* a standard, citable framework (the assignment names it directly).

Alternatives: hand-written loops (no picture, harder to grade), LangChain
AgentExecutor (less explicit control over retries), CrewAI (heavier,
role-oriented rather than graph-oriented). LangGraph is the assignment's
own suggestion — mandatory in practice.

## 5. Why four logical agents?

| Agent | Single job | Why separate |
|---|---|---|
| Router | classify the question | one prompt, one JSON contract, easy to test |
| Retrieval | rewrite + search | owns chunk quality and query wording |
| Tool | calculate | keeps arithmetic away from the LLM |
| Answer + Verifier | write + check | generation and criticism are different skills |

Four small prompts are easier to debug than one giant prompt, and the
assignment explicitly requires this decomposition (PDF p.2 table).

## 6. Why a vector database?

Semantic search needs to find *conceptually similar* text: "cost" should
match a fee table that never uses the word "cost"… it uses "fee". Keyword
search fails there. A vector database stores embeddings and returns nearest
neighbours in milliseconds — locally, offline, for free.

## 7. Why embeddings?

Embeddings turn text into vectors so "how much does it cost" lands close to
"fee" in vector space. Without them, retrieval is keyword matching only.
They are the bridge between human questions and stored documents.

## 8. Why all-MiniLM-L6-v2?

* **Open-source** (MIT) — the assignment demands open-source models.
* **384 dimensions, ~80 MB** — fast on CPU, no GPU needed (master prompt
  §16: normal Windows laptop).
* Strong retrieval baseline; the assignment names it as the example model.
* The assignment permits "such as", so this is compliant, not forced.

## 9. Why FAISS instead of a cloud vector database?

* Assignment rule: **local vector database** (p.1).
* Zero budget, zero accounts, zero data sent anywhere.
* `IndexFlatIP` with normalised vectors = exact cosine search — for a
  30–100 document corpus, exact search is instant and simpler than ANN.
* Chroma was the other allowed option; FAISS has fewer moving parts (no
  server process) and cleaner persistence for a beginner.

## 10. Why Gemini?

* Free tier that comfortably covers our workload (a 30-question evaluation
  uses roughly 100–200 requests; `gemini-2.0-flash` free tier ≈ 15
  requests/minute and ~1,500/day per Google's published limits — always
  check the current limits in AI Studio).
* Official Python SDK (`google-genai`), simple JSON-friendly prompting.
* The assignment lists Gemini explicitly (p.1).
* **Not single-provider-locked**: `src/llm_client.py` also speaks **Groq**
  (free key) and **Ollama** (fully local), and degrades to a `NullLLM`
  offline mode where retrieval-only answers keep the app usable. Mandatory
  choice: provider yes (assignment), specific vendor optional.

## 11. Why Streamlit?

* Pure-Python UI — no HTML/JS skills needed; the assignment's demo can be
  a live app.
* Chat widgets (`st.chat_message`, `st.chat_input`) map 1:1 to our use case.
* Streamlit Community Cloud offers free hosting for public repos (with a
  ~1 GB resource limit — our app is far below it).

## 12. Why deterministic Python tools for calculations?

An LLM asked "what is the urgent fee for a 36-page passport?" will
sometimes answer from memory of an old fee schedule. Our `FeeCalculator`
looks up `config/fee_tables.json` — every entry carries its official
source URL and verification date — and `ProcessingDateCalculator` works
only from **published** durations (`config/service_rules.json`) or a
duration the user explicitly provides. If the table has no answer, the tool
returns status `unavailable` **by design**. The LLM only formats the
result; it can never invent a number. This is the safest defensible
reading of the assignment's "tool agent performs calculations".

## 13. Why Corrective RAG (Yan et al., 2024)?

The paper's core idea — *grade what you retrieved; if it is poor, re-query
before answering* — attacks our project's biggest risk: **retrieval
quality on a small government corpus**. It is also:

* in the assignment's allowed paper list (p.3: "Grade retrieved chunks;
  re-query when they are poor");
* implementable without training any model (a simplified version is
  explicitly acceptable, p.2);
* a clean A/B experiment: V2 vs V3 differ in exactly one component.

Compared with the alternatives on the list: **ReAct** mainly improves tool
loops (our tools are already deterministic and simple); **Self-RAG** needs
special fine-tuned critic models; **HyDE** needs an extra LLM generation
per query (quota-hungry) and helps most on vague open-domain corpora;
**Adaptive-RAG** tunes routing complexity (our router is already explicit);
**Reflexion** overlaps with the verifier-retry loop we already implement;
**Lost in the Middle** is a measurement study rather than a system
component. CRAG gives the best benefit-to-effort for our corpus and time
budget — while remaining honest about what is simplified (next section and
`docs/CORRECTIVE_RAG_IMPLEMENTATION.md`).

## 14. Why is CRAG relevant to government information retrieval?

Official pages mix fee tables with navigation menus and repeated headers,
so raw similarity often surfaces *related-but-wrong* chunks (a renewal-fee
table for a new-application question). Grading before answering — and
re-querying when the best chunk is weak — directly reduces answering from
bad evidence, which for government rules is worse than not answering.

## 15. Limitations of the selected architecture

* **Similarity grader is not the paper's trained evaluator** — thresholds
  (0.45 / 0.25 cosine) are heuristics; results depend on the embedding
  model. Documented, not hidden.
* One corrective round and no web-search fallback (paper has both).
* English-only corpus; official Urdu pages are out of scope.
* LLM judge shares provider bias with the answering model.
* Retrieval quality depends on the student group actually collecting the
  30+ documents — the system cannot answer what was never collected.
* Fee tables age: `fee_tables.json` carries effective dates and must be
  refreshed (the guide explains how).

## 16. Decision table (summary)

| Decision | Mandatory? | Alternatives rejected |
|---|---|---|
| LangGraph | Yes (assignment names it) | ad-hoc loops, CrewAI |
| MiniLM-L6-v2 embeddings | Effectively (assignment example) | OpenAI embeddings (paid, not open), BGE-large (slower CPU) |
| FAISS CPU | Yes (assignment) | Chroma (allowed but server-like), Pinecone (paid cloud) |
| Gemini flash | Optional vendor | Groq, Ollama (both implemented) |
| Streamlit | Practical (free UI + hosting) | Gradio, Flask+JS |
| Deterministic tools | Yes (safety) | LLM-computed arithmetic |
| CRAG extension | Chosen (in allowed list) | six other allowed papers (analysis in §13) |
