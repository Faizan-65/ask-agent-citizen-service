# RUN GUIDE — Pakistan Citizen Services Assistant (AskAgent)

**Read this file top-to-bottom and do every step in order. It assumes you
know nothing about AI development and explains every command in simple
English. Time needed: about 60–90 minutes for Parts 1–11 (one-time setup),
then minutes per day afterwards.**

---

# Part 1 — What is this project? (10 minutes of reading)

## What does the application do?

You type a question like *"What is the fee for a 36-page 5-year passport
with urgent processing?"* and the application:

1. **decides** what is needed (documents? a calculator? both? or is the
   question out of scope?) — the **Router Agent**;
2. **searches** a local database of official Pakistani government pages
   and finds the 5 most relevant text passages — the **Retrieval Agent**;
3. **calculates** fees or expected dates with plain, reliable Python code
   (the LLM never invents numbers) — the **Tool Agent**;
4. **writes** a short answer that cites its sources as [1], [2] and then
   **double-checks** the answer against those sources; if the check fails,
   it searches again (at most 2 retries) — the **Answer + Verifier Agent**;
5. shows everything: the answer, the citations, the tool results, and a
   step-by-step log of which agent did what.

If the answer is not in the collected documents, the application says so
honestly instead of guessing.

## The vocabulary (plain-English definitions)

* **RAG (Retrieval-Augmented Generation):** first *search* your own
  documents for relevant text, then let the LLM write the answer *using
  only that text*. This is what stops the chatbot from making things up.
* **Embedding:** a way of turning a piece of text into a list of ~384
  numbers (a "vector") so that texts with similar meaning get similar
  numbers. Similar texts end up close together in vector space.
* **Vector database:** a database that stores those vectors and can find,
  in milliseconds, "which stored texts are closest to this question?".
  We use **FAISS**, which runs on your own computer — nothing is uploaded.
* **AI agent:** an LLM with a narrow, well-defined job that returns
  structured output (here: JSON decisions), not just free text.
* **LangGraph:** a Python framework where each agent is a *node* in a
  graph and the arrows decide what runs next. It also draws the graph
  picture you must include in your report.
* **Corrective RAG (the research paper part):** before answering, grade
  the retrieved chunks (good / okay / bad). If the best chunk is bad,
  rewrite the search query and search again (one corrective round).
  Paper: Yan et al., 2024, arXiv:2401.15884 — it is on the assignment's
  allowed paper list.
* **Chunk:** a ~300-token (≈ 200-word) slice of a document. Whole
  documents are too big to search precisely; chunks are the unit we embed
  and retrieve, with 50 tokens of overlap so nothing important falls
  between two chunks.

## Why these technology choices?

All free (assignment rule): Gemini free-tier API for the LLM (with Groq
and local Ollama as alternatives), `all-MiniLM-L6-v2` embeddings running
on your CPU, FAISS as a local vector database, Streamlit for the
interface. Full justifications: `ARCHITECTURE_AND_DESIGN_DECISIONS.md`.

## Files you will touch most

| File | Why |
|---|---|
| `.env` | you create it — holds your API key |
| `data/metadata.csv` | the list of your collected documents |
| `config/fee_tables.json`, `config/service_rules.json` | verified fees/durations for the calculators |
| `RUN_GUIDE.md` (this file) | your instructions |

---

# Part 2 — Install the software (once)

You need three programs: **Python**, **VS Code** and **Git**.

## 2.1 Python 3.10 or newer

1. Open <https://www.python.org/downloads/> in your browser.
2. Download the latest Python 3 **for your operating system**.
3. **Windows users:** run the installer and TICK the checkbox
   **"Add python.exe to PATH"** at the bottom — this is the single most
   common installation mistake.
4. Verify — open a NEW terminal (Command Prompt / PowerShell / Terminal)
   and type:

```
python --version
```

   **Expected output:** `Python 3.12.x` (any 3.10+ is fine).
   *If it says `'python' is not recognized...`* → PATH was not set;
   reinstall and tick the box, or see Part 15.

## 2.2 VS Code (a friendly editor)

1. Download from <https://code.visualstudio.com/> and install.
2. Verify: the program opens. Open its built-in terminal with
   **Terminal → New Terminal** (menu) or `Ctrl+ö`/`Ctrl+~`.
3. Recommended extension: **Python** (published by Microsoft) —
   Extensions panel → search "Python" → Install.

## 2.3 Git (optional but recommended)

1. Download from <https://git-scm.com/downloads> and install with the
   default options.
2. Verify: `git --version` → `git version 2.x`.

> You can complete the whole project without Git, but the report/presentation
> is easier if your group tracks versions.

---

# Part 3 — Get the project onto your computer

1. **Download** `Pakistan_Citizen_Services_Assistant.zip` (the file your
   teammate / the build machine produced).
2. **Extract it:** right-click → *Extract All...* (Windows) or double-click
   (macOS/Linux). You now have a folder `CitizenServicesAgent`.
3. **Move it** somewhere you keep your work, e.g. `C:\Projects\` or
   `~/Projects/`. Avoid folders with spaces in the name if possible.
4. **Open it in VS Code:** File → Open Folder... → select
   `CitizenServicesAgent`.
5. **Open the terminal inside VS Code:** menu Terminal → New Terminal.
   The prompt should now show something like
   `...\CitizenServicesAgent>`. **All commands in this guide are typed
   into this terminal.**

---

# Part 4 — Create and activate the virtual environment (once)

A **virtual environment** is a private, project-only Python setup so this
project's packages never clash with anything else on your laptop.

## 4.1 Create it

Type this in the VS Code terminal (you must be inside the project folder):

**Windows:**
```
python -m venv .venv
```
**macOS / Linux:**
```
python3 -m venv .venv
```

*What it does:* creates a folder `.venv` containing a private Python.
*Expected output:* none (silence = success). A new `.venv` folder appears
in the Explorer sidebar.

## 4.2 Activate it

**Windows (PowerShell):**
```
.venv\Scripts\Activate.ps1
```
**Windows (Command Prompt):**
```
.venv\Scripts\activate.bat
```
**macOS / Linux:**
```
source .venv/bin/activate
```

*What activation does:* puts the private Python first in line, so
`python` and `pip` now refer to the project's copies.
*How you know it worked:* your prompt now starts with `(.venv)`.

### If PowerShell blocks activation (red error mentioning
"running scripts is disabled")

This is Windows' execution policy, not a broken install. Allow local
scripts for YOUR USER only, then activate again:

```
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Answer `Y` if asked. Then re-run the Activate command.

> **Every future session:** open the project in VS Code, open a terminal,
> activate (step 4.2). If the prompt shows `(.venv)`, you are ready.

---

# Part 5 — Install the Python packages (once, ~10 minutes)

With `(.venv)` active, run:

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*What it does:* downloads and installs every library the project needs
(listed and commented in `requirements.txt`).
*Expected output:* many lines ending with `Successfully installed ...`.
*Time:* 5–15 minutes depending on internet speed (the `torch` package is
large).

**Linux users (optional, saves ~1 GB):** install the CPU-only torch first:
```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Verify** the four most important ones:

```
python -c "import langgraph, faiss, sentence_transformers, streamlit; print('core packages OK')"
```

*Expected output:* `core packages OK`.
*If an install fails:* read the LAST error line; 90% of the time it is a
network problem — rerun the same command. Otherwise see Part 15.

---

# Part 6 — Configure your free API key (once, ~10 minutes)

The LLM (the writing brain) runs on Google's Gemini API. The **free tier**
is enough for this whole project. Your key is a secret: the project reads
it from a file that is never uploaded or committed.

## 6.1 Get the key

1. Open <https://aistudio.google.com/apikey> in your browser.
2. Sign in with any Google account.
3. Click **Create API key** → copy the long string (starts with `AIza...`).

## 6.2 Put it into the project

1. In VS Code, copy the provided file `.env.example` and rename the copy
   to exactly **`.env`** (right-click → Copy → Paste → rename).
2. Open `.env` and replace `paste_your_key_here` with your key:
   ```
   GEMINI_API_KEY=AIza...your...key...
   ```
   (no quotes, no spaces around the `=`).
3. Save. `.gitignore` already excludes `.env`, and the packaging step
   (Part 14) never includes it in the ZIP.

## 6.3 Test the connection

```
python -c "from src.config import get_settings; from src.llm_client import make_llm; llm = make_llm(get_settings()); print(llm.provider_name, llm.model_name)"
```

*Expected output:* `gemini gemini-2.0-flash` — **without** the offline
warning. If you see `none none`, the `.env` name or content is wrong.

**Protecting the key:** never paste it into chats, reports or code files;
never commit `.env`; if it ever leaks, delete it in AI Studio and create a
new one.

**If the free quota runs out** (error mentioning 429 / quota / rate
limit): wait a minute (per-minute limits) or until the next day (daily
limits reset at midnight Pacific time); the project caches responses to
stretch the quota. Good backups: create a free key at
<https://console.groq.com> and set `LLM_PROVIDER=groq` + `GROQ_API_KEY=...`
in `.env`; or install Ollama (<https://ollama.com>), run
`ollama pull llama3.1:8b` and set `LLM_PROVIDER=ollama`.

> The app and most commands ALSO WORK WITHOUT any key (offline
> "retrieval-only mode") — you just will not get written-out answers,
> and the final experiments need a working LLM.

---

# Part 7 — Collect the official documents (the corpus)

**Goal:** at least 30 official documents (the assignment requires 30; the
project ships with 8 starter documents — 6 downloaded from the official
sites + 2 clearly-marked NADRA samples that you will replace).

Full details with checklists: `DATA_COLLECTION_GUIDE.md`. The short path:

## 7.1 See what to collect

```
python scripts/collect_documents.py --suggestions
```

*Expected output:* a list of official pages per authority (DGI&P, NADRA,
DLIMS, FBR) with what each page is good for.

## 7.2 Collect pages (repeat for each document)

```
python scripts/collect_documents.py --url https://dgip.gov.pk/passport/ordinary-passport.php --category passports --title "DGI&P - Ordinary Passport Requirements, Fee Table and Processing Times" --source-name "DGI&P Official Website"
```

*Expected output:*
```
Downloading: https://dgip.gov.pk/...
Saved: data\raw_documents\passports\PASS-03_...html
Registered as PASS-03 in data/metadata.csv
```

* `--category` is one of: `passports`, `nadra`, `driving_licence`, `fbr`.
* The page is saved into the matching folder under `data/raw_documents/`
  and one row is added to `data/metadata.csv` (title, source, date,
  content hash). Duplicate content is detected and skipped automatically.
* If a site blocks the automatic download (NADRA does): open the page in
  your normal browser, save it with `Ctrl+S` into the right folder, then
  register it:
  ```
  python scripts/collect_documents.py --register-file data/raw_documents/nadra/mypage.html --category nadra --title "NADRA - How to apply for a Smart CNIC" --source-name "NADRA official website" --source-url https://www.nadra.gov.pk/how-to/snic
  ```

## 7.3 Replace the two SAMPLE files (important)

`data/raw_documents/nadra/NADRA_SAMPLE_*.md` are hand-written placeholders
(warning header included) so the pipeline runs before you collect real
pages. Delete them once you have real NADRA pages registered, and keep
`data/test_questions.json` consistent with your document ids (the
validator, next step, lists any missing ids).

## 7.4 Validate the corpus

```
python scripts/validate_corpus.py
```

*Expected output:* an inventory table (documents per category), warnings
for duplicates/missing files, and a final verdict line. **PASSED** needs
≥30 valid, duplicate-free documents and every document id that
`data/test_questions.json` expects.

## 7.5 Update the fee tables while you are at it

Open `config/fee_tables.json`. Entries marked `verified_official_site`
were copied from the official pages (passport fees/times, DLIMS fees, FBR
free registration). Entries marked `needs_verification` (NADRA) came from
widely reported 2025 figures — confirm them on nadra.gov.pk and update
the number + status + `collected_date`. Entries marked
`unavailable_not_published` stay honestly empty; the calculator will say
"unavailable" for them (that is a feature, not a bug).

---

# Part 8 — Build the vector database (once per corpus change)

This single command runs the whole Part-A pipeline: load → clean → chunk
(~300 tokens, 50 overlap) → embed (MiniLM on your CPU) → build and save
the FAISS index.

```
python scripts/build_index.py
```

**Order of operations it performs (and expected output):**

```
1) Loading corpus metadata from data/metadata.csv
   loaded 8 documents (0 skipped, 0 notes)        ← your numbers will differ
2) Loading embedding backend 'minilm' (first MiniLM run downloads ~80 MB)
   backend: minilm:sentence-transformers/all-MiniLM-L6-v2, dimension 384
3) Cleaning and chunking documents
   36 chunks (avg 180 tokens)                     ← example numbers
4) Computing embeddings (CPU)
5) Saving FAISS index
   integrity check passed
Done in 10.3s: 36 chunks indexed in vector_store.
```

* **First run downloads the ~80 MB embedding model** from Hugging Face —
  one time only, everything works offline afterwards.
* *Expected time:* 10–60 seconds for 30 documents (plus the one-time
  model download).
* Built files appear in `vector_store/` (`index.faiss`, `chunks.jsonl`,
  `meta.json`).

**Useful variants:**

```
python scripts/build_index.py --incremental   # add only NEW documents (fast)
python scripts/build_index.py --backend hashing  # offline test mode, no model download, weaker retrieval
```

## 8.1 Verify the index works (retrieval test)

```
python -c "from src.config import get_settings; from src.embeddings import get_embedder; from src.vector_store import VectorStore; s = get_settings(); e = get_embedder(s.embedding); st, w = VectorStore.load('vector_store', expected_embedder=e.name); print('chunks:', len(st), '| warnings:', w); print(st.search(e.embed_one('passport fee 36 pages'), k=2)[0][0].document_title)"
```

*Expected output:* the number of chunks, `warnings: []`, and a document
title containing something about passports/fees.

**If anything fails here:** almost always the corpus (Part 7) — rerun
`validate_corpus.py` and read the warnings. Corrupt `vector_store/`
folder? Delete its contents and rebuild.

---

# Part 9 — Run the agents (no key needed for this test)

## 9.1 The easy way: the Streamlit app (next Part)

The Chat tab prints an **Agent activity** log after every answer — that
log IS the four agents in action.

## 9.2 A scripted look at the workflow

```
python - <<'PY'
from src.config import get_settings
from src.logging_config import setup_logging
from src.llm_client import make_llm
from src.embeddings import get_embedder
from src.vector_store import VectorStore
from src.retrieval import Retriever
from src.graph import AskAgentWorkflow
settings = get_settings(); setup_logging("ERROR", None)
llm = make_llm(settings)
embedder = get_embedder(settings.embedding)
store, _ = VectorStore.load("vector_store", expected_embedder=embedder.name)
wf = AskAgentWorkflow(settings, llm, Retriever(embedder, store, settings))
r = wf.ask("What is the fee for a 36-page 5-year passport with urgent processing?", "v2")
for step in r.trace:
    print(f"{step.node:12} | {step.message}")
print("\nANSWER:\n", r.answer)
PY
```

*Expected output (with a key):* trace lines for `router`, `retrieval`,
`tool`, `answer`, `verifier`, then a cited answer like *"The urgent
processing fee for a 36-page, 5-year ordinary e-Passport is Rs 15,000
[1]..."*.
*Expected output (without a key):* trace shows the keyword router; the
answer is labelled *Retrieval-only mode* and shows the official excerpt
plus the tool result `Rs 15,000` — the tools work fully offline.

## 9.3 Inspect the architecture picture

```
python scripts/generate_graph_image.py
```

Writes `docs/AGENT_WORKFLOW_DIAGRAM.png` (this is the picture for your
report) and `docs/AGENT_WORKFLOW.mmd` (open <https://mermaid.live> and
paste the file contents for a pretty interactive version).

## 9.4 Test the retry behaviour

Ask a question whose answer is NOT in your corpus but is
passport-related (the verifier may reject weak answers):

```
... wf.ask("What is the passport renewal rule for citizens living in Antarctica?", "v2")
```

Watch `r.retries_used` — it must never exceed 2 (assignment cap), and the
final answer carries an explicit warning when confidence remained low.
The automated test `pytest tests/test_graph.py -q` proves the cap.

---

# Part 10 — Corrective RAG (V3): what to look at

V3 is the same workflow plus a **grading + corrective re-query** step
between retrieval and answering (`src/corrective_rag.py`; paper: Yan et
al. 2024).

**How relevance is evaluated:** every retrieved chunk carries its cosine
similarity score. The grader compares the best score with thresholds from
`config/settings.yaml`:

* `correct >= 0.45` → evidence is good, answer directly;
* `0.25 <= score < 0.45` → ambiguous: refine the query with keywords from
  the best chunk and search once more;
* `score < 0.25` → wrong: rewrite the query (LLM, or keyword fallback)
  and search once more.

Merged results are re-ranked and the top-5 go to the answer agent.

**Verify it actually executes:** ask in the app with **V3** selected and
open the expander **"Corrective RAG actions (V3)"** — you will see lines
like `CRAG graded 5 chunks (1 correct, 2 ambiguous, 2 wrong; best
similarity 0.37) ... query rewritten and corrective retrieval performed`.
If the initial retrieval is already strong you will see the short
version: `CRAG graded 5 chunks (5 correct, 0 ambiguous, 0 wrong ...)` and
no corrective round (rounds only trigger on weak evidence).

**Tune it:** `corrective_rag:` block in `config/settings.yaml`
(thresholds, `max_corrective_rounds`, `use_llm_grader: true` to use the
LLM as the grader instead of similarity thresholds — costs extra quota).

**Honesty note for the report:** this is the assignment's allowed
simplification ("grade retrieved chunks; re-query when they are poor").
What we did NOT implement from the paper (trained evaluator,
decompose-recompose, web search) is listed in
`docs/CORRECTIVE_RAG_IMPLEMENTATION.md` — say this openly in Part C of
the report.

---

# Part 11 — Start the Streamlit app

```
streamlit run app.py
```

*Expected output:* a local URL appears, by default
**http://localhost:8501** — the browser normally opens by itself; if not,
open that address manually.
*Stop the app:* press `Ctrl+C` in the terminal.

## The interface

* **Sidebar** — system status (LLM provider, embeddings, index size) and
  the version switch: **V2** (AskAgent) vs **V3** (AskAgent + Corrective
  RAG). For the demo, show both.
* **Chat tab** — type a question, press Enter. Above the answer you may
  see badges (declined / extractive / retried). Expanders under each
  answer show **Agent activity**, **Sources** (official titles + URLs +
  excerpts), **Tool results** and **Corrective RAG actions**.
* **Calculators tab** — the two tools standalone: pick a service, press
  *Calculate fee* / *Estimate completion date*. Green = verified answer,
  yellow = honest "unavailable" (check the official website).
* **Evaluation tab** — appears after you run the experiments (Part 12).
* **About tab** — project summary.

**Good demo questions:** the fee for a 36-page 5-year passport (tool +
documents); *"If I submit my normal passport application today, when will
it be ready?"* (processing-date tool); *"How do I apply for a new Smart
CNIC?"* (documents); *"What is the weather in Karachi tomorrow?"*
(polite decline).

**If the browser shows an error page:** read the terminal — the
traceback names the problem; `docs/TROUBLESHOOTING.md` covers the common
ones. Port taken? `streamlit run app.py --server.port 8502`.

---

# Part 12 — Run the experiments (Part D of the assignment)

**Prerequisite:** a working API key (Part 6), a built index from your
final corpus (Part 8), and `data/test_questions.json` unchanged (30
questions: 18 document / 8 tool / 4 unanswerable).

## 12.1 The full run

```
python scripts/run_evaluation.py --versions v1,v2,v3
```

*Expected output:* one line per question per version, then a results
table:

```
[v2] Q01: What is the fee for a 36-page, 5-year ordinary e-Passport...
Scoring answers with the LLM judge (correctness + faithfulness)...
================ RESULTS ================
| Metric             | v1  | v2  | v3  |
|---                 |---  |---  |---  |
| questions_answered | 30  | 30  | 30  |
| correctness_mean   | ... | ... | ... |
...
Summary:     evaluation/results/run_20261127_101500/summary.json
```

**Time & quota:** roughly 90 LLM calls per complete run
(30 answers × 3 versions) + 180 judge calls (only the first time);
with caching and the free tier this is comfortably under the daily
limits. Total wall time: ~15–30 minutes.

## 12.2 Resume an interrupted run

If your laptop slept / internet died / quota ran out: run the SAME
command with the run id printed at the start:

```
python scripts/run_evaluation.py --versions v1,v2,v3 --run-id run_20261127_101500
```

Completed questions are skipped automatically (they are already in
`results.jsonl`); only the missing work executes. Judge scoring is
resumable the same way.

**Shortcuts:** `--limit 5` (first 5 questions only — a quick pipeline
check), `--no-judge` (skip judging this pass to save quota).

## 12.3 Validate the judge yourself (assignment requirement)

Step 1 — create the sheet (uses the first 10 judged answers):
```
python scripts/validate_judge.py --sample 10
```
→ writes `reports/judge_validation_sheet.csv`.

Step 2 — open the CSV in Excel/Sheets, read each question + answer with
YOUR own judgement, and type your score (1–5) in the `human_score`
column. Save.

Step 3 — compare:
```
python scripts/validate_judge.py --compare reports/judge_validation_sheet.csv
```
→ prints exact agreement, agreement within ±1, and mean absolute error;
saves `reports/judge_validation_report.md`. Report these three numbers.

## 12.4 Make the charts and tables

```
python scripts/generate_reports.py
```
→ writes `reports/chart_scores.png`, `reports/chart_recall.png`,
`reports/chart_tools_refusals.png` (the assignment's bar charts) and
`reports/results_table.md` (the table for the report).

## 12.5 Inspect failure cases

Open `reports/failure_cases.md` — the three lowest-judged answers with
their question, sources, retrieval scores, CRAG actions, tool results and
the judge's justification. For the report, write one short paragraph per
case explaining WHY it failed and one concrete improvement (see the
report template §5).

**Never fabricate results.** If a run was partial, say so; the summary
records how many questions each metric covers (`correctness_n`,
`recall_n`, ...).

---

# Part 13 — Free deployment (optional)

**Best option: Streamlit Community Cloud** (free for public apps from a
public GitHub repository).

1. Push the project to a **public** GitHub repo (make sure `.gitignore`
   works — `.env` must NOT be uploaded; verify with
   `git status` that `.env` is not listed).
2. Go to <https://share.streamlit.io> → sign in with GitHub →
   **New app** → pick the repo, branch `main`, main file `app.py` →
   Deploy.
3. **Secrets:** in the app settings → Secrets, add:
   ```
   GEMINI_API_KEY = "AIza..."
   ```
   (never commit the real key; the cloud reads it from Secrets, not from
   a file).
4. **Limitations to state honestly in the presentation:** free apps get a
   small container (~1 GB RAM class); the app sleeps when unused (first
   visitor after a while waits ~a minute); the vector index and logs are
   NOT persistent across restarts — the app rebuilds/loads from the repo,
   so keep `vector_store/` committed (remove it from `.gitignore` for the
   deployment branch) or rebuild on boot; large-scale public use is out
   of scope.

**Simplest reliable option: present locally** (`streamlit run app.py`)
with a screen-recorded backup video (next Part). This is completely
acceptable for the assignment demo.

---

# Part 14 — Final submission

## 14.1 Generate the report

1. Fill `report/REPORT_TEMPLATE.md` (replace every 【placeholder】).
2. Insert your table from `reports/results_table.md` and the three charts
   from `reports/`.
3. Insert `docs/AGENT_WORKFLOW_DIAGRAM.png` (required: "the graph picture
   generated by LangGraph").
4. Export to PDF (VS Code Markdown PDF extension / Word / Google Docs) —
   keep it **at most 6 pages**.
5. Write the contribution statements (all members).

## 14.2 Prepare the presentation (last classes of the semester)

* 15–20 minutes, EVERY member presents a part (individual marks).
* Suggested split: problem + corpus | architecture + agents | the CRAG
  paper explained simply | results + failure cases | live demo.
* **Backup video:** screen-record the app answering 3 questions
  (Win+Alt+R on Windows Xbox Game Bar, or any recorder) and save it as
  `demo_backup.mp4` — the assignment explicitly asks for this in case the
  live demo fails.
* Every member must be able to explain ANY part (individual viva) —
  `docs/AGENT_WORKFLOW.md` is written exactly for this.

## 14.3 Create the submission ZIP

From the terminal, INSIDE the project folder:

**Windows (PowerShell):**
```
Compress-Archive -Path * -DestinationPath ..\Pakistan_Citizen_Services_Assistant.zip
```
**macOS / Linux:**
```
cd .. && zip -r Pakistan_Citizen_Services_Assistant.zip CitizenServicesAgent -x "*/.venv/*" "*/__pycache__/*" "*/.llm_cache/*" "*/logs/*" "*/.env"
```

**The ZIP must contain:** code, configs, `data/` (corpus + metadata +
test questions), tests, docs, `RUN_GUIDE.md`, the report PDF, and the
generated pictures — but **NOT** `.venv`, `__pycache__`, `.llm_cache`,
`logs/`, and above all **NOT `.env`** (check by listing the ZIP!).

## 14.4 Verify before submitting

1. Extract the ZIP into a NEW folder.
2. Follow Part 4 → Part 5 → Part 8 → Part 11 quickly (skip key setup;
   the app should run in retrieval-only mode).
3. Confirm the report PDF is inside and opens.
4. Confirm no file contains your key: search the extracted folder for the
   first 6 characters of your key — zero hits expected.

---

# Part 15 — Complete troubleshooting

(Also in `docs/TROUBLESHOOTING.md` — the same content, kept here for one-stop reading.)

## Terminal basics — what/where/why

Every command in this guide is typed into the **VS Code terminal with the
project folder open and `(.venv)` active**. If a command "is not
recognized": (a) check the `(.venv)` prefix, (b) check you are in the
project folder (`cd` there), (c) on Windows use `python` not `python3`.

## Setup problems

| Error / symptom | Why | Fix |
|---|---|---|
| `'python' is not recognized` | PATH not set (Windows) | reinstall Python with "Add to PATH" ticked; open a NEW terminal |
| `cannot activate... running scripts is disabled` | PowerShell policy | `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` → `Y` → retry |
| pip install fails with a red block | usually network; sometimes old pip | `python -m pip install --upgrade pip` then rerun; check internet; campus proxy? try a phone hotspot |
| `pip install torch` downloads 2 GB+ | Linux CUDA build | `pip install torch --index-url https://download.pytorch.org/whl/cpu` first, then `pip install -r requirements.txt` |
| `ModuleNotFoundError: No module named 'src'` | wrong working directory | `cd` into `CitizenServicesAgent` first |

## Key and quota problems

| Error / symptom | Why | Fix |
|---|---|---|
| `No GEMINI_API_KEY found` / app in Retrieval-only mode | `.env` missing/misnamed | rename the copy to exactly `.env`; key pasted after `GEMINI_API_KEY=`; save; restart the app |
| `Gemini rejected the API key` | invalid/revoked key | create a new key at aistudio.google.com/apikey |
| `429` / quota / rate limit messages | free-tier limits | wait 1 minute or until the daily reset; keep caching on; `--no-judge` for evaluation; switch to Groq/Ollama (Part 6.3) |

## Corpus and index problems

| Error / symptom | Why | Fix |
|---|---|---|
| `metadata.csv is missing required columns` | header edited wrongly | restore the header from DATA_COLLECTION_GUIDE §5 |
| `File listed in metadata.csv does not exist` | file moved/renamed | fix the `local_file_path` column |
| `no extractable text (likely a scanned PDF)` | image-only PDF | find an HTML version or a real PDF (guide §6) |
| `The vector store is empty` | index not built | `python scripts/build_index.py` |
| `Index was built with embedder '...' but querying with '...'` | backend switched | rebuild the index with the current backend |
| Duplicate-document warnings | same page collected twice | remove the extra row/file; rebuild |
| Calculators answer "unavailable" | honest by design for unverified entries | verify the figure officially, update `config/fee_tables.json` (guide §8) |

## Running problems

| Error / symptom | Why | Fix |
|---|---|---|
| `streamlit: command not found` | venv inactive | activate; or `python -m streamlit run app.py` |
| Evaluation says `build the vector index first` | no index yet | Part 8 |
| Evaluation repeats questions | no `--run-id` given | rerun with `--run-id run_XXXX` |
| Judge scores missing | judge skipped / quota | rerun with the same `--run-id` (only missing scores run) |
| `dot: command not found` (diagrams) | Graphviz missing | install from graphviz.org; Mermaid source is written anyway |
| App crashes on a question | should not happen — if it does | read `logs/app.log`, report the traceback to your group/instructor |

---

## One-page command cheat sheet

| Task | Command |
|---|---|
| Activate environment | `.venv\Scripts\Activate.ps1` (Win) / `source .venv/bin/activate` (Mac/Linux) |
| Install packages | `pip install -r requirements.txt` |
| Suggest official pages | `python scripts/collect_documents.py --suggestions` |
| Collect one page | `python scripts/collect_documents.py --url URL --category CAT --title "T" --source-name "S"` |
| Validate corpus | `python scripts/validate_corpus.py` |
| Build index | `python scripts/build_index.py` |
| Start app | `streamlit run app.py` |
| Run experiments | `python scripts/run_evaluation.py --versions v1,v2,v3` |
| Resume a run | `python scripts/run_evaluation.py --run-id run_XXXX` |
| Validate judge | `python scripts/validate_judge.py --sample 10` → fill CSV → `--compare reports/judge_validation_sheet.csv` |
| Charts | `python scripts/generate_reports.py` |
| Workflow picture | `python scripts/generate_graph_image.py` |
| Architecture picture | `python scripts/generate_architecture_diagram.py` |
| All tests | `python -m pytest -q` |

**You now have everything: collect → build → ask → experiment → report →
ZIP. Good luck with the presentation!**
