# Troubleshooting — every common error and its fix

## Installation and environment

| Symptom | Cause | Fix |
|---|---|---|
| `python: command not found` | Python not installed / not on PATH | Reinstall from python.org and tick **"Add python.exe to PATH"** (Windows); reopen the terminal afterwards |
| `python` works but `pip` not | pip missing | `python -m ensurepip --upgrade` |
| `.venv\Scripts\Activate.ps1 ... running scripts is disabled` | PowerShell execution policy | `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` then activate again (see RUN_GUIDE Part 4) |
| `pip install torch` downloads 2 GB+ | Linux pip pulls CUDA build | `pip install torch --index-url https://download.pytorch.org/whl/cpu` first |
| `ModuleNotFoundError: No module named 'src'` | running a script from another folder | `cd` into the project folder first; all scripts add the project root themselves |

## Configuration and keys

| Symptom | Cause | Fix |
|---|---|---|
| `No GEMINI_API_KEY found` | `.env` missing or wrong name | Copy `.env.example` → `.env`; paste your key after `GEMINI_API_KEY=`; save |
| `Gemini rejected the API key` | invalid key / wrong project | create a fresh key at aistudio.google.com/apikey; paste without quotes/spaces |
| `Gemini free-tier quota/rate limit reached` (429) | RPM/RPD exceeded | wait a minute (RPM) or until the daily reset; keep `cache_enabled: true`; run evaluation with `--no-judge` if needed; or switch `LLM_PROVIDER=groq` with a free Groq key |
| App says "Retrieval-only mode" | no key found at startup | add the key, then restart Streamlit |

## Corpus and index

| Symptom | Cause | Fix |
|---|---|---|
| `metadata.csv is missing required columns` | hand-made CSV header wrong | copy the header row from `DATA_COLLECTION_GUIDE.md` §5 |
| `File listed in metadata.csv does not exist` | moved/renamed file | fix `local_file_path` (relative to the project root) |
| `no extractable text (likely a scanned PDF)` | image-only PDF | find an HTML/PDF version with a text layer (guide §6) |
| `The vector store is empty` / app shows "Vector index not found" | index never built | `python scripts/build_index.py` |
| `Index was built with embedder '...' but you are querying with '...'` | backend switched after building | rebuild: `python scripts/build_index.py` (embedder names must match) |
| `INTEGRITY WARNING: duplicate chunk hashes` | same page collected twice | `python scripts/validate_corpus.py`, remove the duplicate row/file, rebuild |
| Sitemap/tool says a service is `unavailable` | entry intentionally marked unverified/absent | verify on the official site and update `config/fee_tables.json` (guide §8) |

## Running things

| Symptom | Cause | Fix |
|---|---|---|
| `streamlit: command not found` | venv not active | activate `.venv` first; or `python -m streamlit run app.py` |
| Streamlit port already in use | another app running | `streamlit run app.py --server.port 8502` |
| Evaluation says `build the vector index first` | no `vector_store/index.faiss` | `python scripts/build_index.py` |
| Evaluation repeats questions after restart | you did not pass `--run-id` | resume with `--run-id run_XXXX` (printed at start) |
| Judge scores missing in summary | judge skipped (`--no-judge`) or quota hit | re-run the same command **with** `--run-id` — only missing judge calls run |
| Charts say `No evaluation run found` | nothing evaluated yet | run `scripts/run_evaluation.py` first |
| `dot: command not found` (diagram scripts) | Graphviz missing | install Graphviz (graphviz.org) and re-run; Mermaid source is produced regardless |

## Streamlit app

| Symptom | Cause | Fix |
|---|---|---|
| Chat shows a red error box with a traceback | bug — please report it; the app is designed to catch errors | check `logs/app.log` for the full trace |
| Calculators show a yellow "unavailable" box | honest answer: figure not in the verified tables | verify the fee on the official site; update the JSON config |
| App very slow the first time | MiniLM model downloading (~80 MB) | wait; subsequent loads are seconds |

## Still stuck?

1. Read `logs/app.log` (rotating, keeps the last 2 MB).
2. Re-run the failing command and copy the **full** terminal text.
3. Ask your group / instructor; include the log excerpt and the command.
