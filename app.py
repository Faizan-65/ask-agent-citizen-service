"""Streamlit user interface for the Pakistan Citizen Services Assistant.

Run with:   streamlit run app.py

Tabs:
  * Chat      - ask questions; see the agent activity, citations and tools
  * Calculators - the two Track-3 tools on their own (fee, processing date)
  * Evaluation  - V1/V2/V3 comparison dashboard
  * About       - quick project summary and links to the full guides

Everything degrades gracefully: missing API key -> retrieval-only mode;
missing index -> clear build instructions; calculator/data errors -> red
boxes instead of crashes.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings, resolve_path  # noqa: E402
from src.logging_config import setup_logging, get_logger  # noqa: E402
from src.llm_client import NullLLM, make_llm  # noqa: E402
from src.embeddings import get_embedder  # noqa: E402
from src.vector_store import VectorStore, VectorStoreError  # noqa: E402
from src.retrieval import Retriever  # noqa: E402
from src.graph import AskAgentWorkflow  # noqa: E402
from src.tools import FeeCalculator, ProcessingDateCalculator  # noqa: E402

logger = get_logger("app")

st.set_page_config(
    page_title="Pakistan Citizen Services Assistant (AskAgent)",
    page_icon="🇵🇰",
    layout="wide",
)

settings = get_settings()
setup_logging(settings.logging.level, resolve_path(settings.logging.file))


# ------------------------------------------------------------------ resources
@st.cache_resource(show_spinner="Loading AskAgent components...")
def load_components():
    llm = make_llm(settings)
    embedder = get_embedder(settings.embedding)
    store_dir = resolve_path(settings.paths.vector_store_dir)
    if not (store_dir / "index.faiss").exists():
        return {"llm": llm, "embedder": embedder, "store": None,
                "workflow": None, "retriever": None, "warning":
                "Vector index not found. Build it first:\n\n"
                "    python scripts/build_index.py"}
    store, warnings = VectorStore.load(store_dir, expected_embedder=embedder.name)
    retriever = Retriever(embedder, store, settings)
    workflow = AskAgentWorkflow(settings, llm, retriever)
    return {"llm": llm, "embedder": embedder, "store": store,
            "retriever": retriever, "workflow": workflow,
            "warning": "\n".join(warnings)}


components = load_components()
llm = components["llm"]
offline_mode = isinstance(llm, NullLLM)

# ------------------------------------------------------------------ sidebar
st.sidebar.title("Pakistan Citizen Services Assistant")
st.sidebar.caption("CS5004 - Agentic RAG (AskAgent, Track 3, + Corrective RAG)")

with st.sidebar:
    st.subheader("System status")
    st.markdown(
        f"- **LLM provider:** {llm.provider_name} "
        f"({llm.model_name})"
        + (" - OFFLINE MODE: retrieval-only answers"
           if offline_mode else "")
    )
    st.markdown(f"- **Embeddings:** {components['embedder'].name}")
    store = components.get("store")
    st.markdown(
        f"- **Vector index:** {'not built' if store is None else f'{len(store)} chunks'}"
    )
    if components.get("warning"):
        st.warning(components["warning"])

    st.subheader("System version")
    version = st.radio(
        "Which system should answer?",
        ["v2", "v3"],
        format_func=lambda v: ("V2 - AskAgent (standard RAG + 4 agents)"
                               if v == "v2"
                               else "V3 - AskAgent + Corrective RAG (paper extension)"),
        index=1,
        help="Compare both in the evaluation tab. V3 grades retrieval "
             "quality and re-queries when evidence is weak.",
    )
    st.divider()
    st.markdown(
        "**Guides (open the files in the project folder)**\n"
        "- RUN_GUIDE.md - start here\n"
        "- DATA_COLLECTION_GUIDE.md - collect the 30+ documents\n"
        "- docs/AGENT_WORKFLOW.md - how the agents work\n"
        "- docs/CORRECTIVE_RAG_IMPLEMENTATION.md - the paper extension"
    )

tabs = st.tabs(["💬 Chat", "🧮 Calculators", "📊 Evaluation", "ℹ️ About"])

# ------------------------------------------------------------------ chat
chat_tab = tabs[0]

if "messages" not in st.session_state:
    st.session_state.messages = []

if offline_mode:
    st.info(
        "**Retrieval-only mode** - no LLM API key found, so answers show "
        "retrieved official excerpts instead of written text. Add your free "
        "Gemini key to `.env` (see RUN_GUIDE.md, Part 6) and restart."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for extra_title, extra_body in message.get("extras", []):
            with st.expander(extra_title):
                st.markdown(extra_body)

question = st.chat_input(
    "Ask about passports, NADRA CNIC, Punjab driving licences or FBR tax..."
)
if question:
    question = question.strip()
    if not question:
        st.warning("Please type a question first.")
    elif components.get("workflow") is None:
        st.error(components["warning"])
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Agents are working (router -> retrieval/tool -> "
                            "answer -> verifier)..."):
                try:
                    result = components["workflow"].ask(question, version=version)
                except Exception as exc:  # noqa: BLE001
                    st.error(
                        f"Something went wrong while answering: {exc}\n\n"
                        "Check `logs/app.log` and RUN_GUIDE.md, Part 15 "
                        "(troubleshooting)."
                    )
                    result = None

            if result is not None:
                badge = ""
                if result.refusal:
                    badge = "🚫 *This question was declined / answered with "
                    badge += "'information not available'.*  \n"
                if result.extractive_only:
                    badge += "📎 *Extractive answer (no LLM key).*  \n"
                if result.retries_used:
                    badge += f"🔁 *Verifier requested {result.retries_used} extra search(es).*  \n"
                st.markdown(badge + result.answer)

                extras = []
                trace_lines = "\n".join(
                    f"**{i}. {step.node}** - {step.message}"
                    for i, step in enumerate(result.trace, start=1)
                )
                extras.append(("🤖 Agent activity", trace_lines or "-"))

                if result.sources:
                    src_lines = "\n\n".join(
                        f"**[{s['number']}] {s['title']}**  \n"
                        f"{s['source_name']} - {s['url']}"
                        + (f" (page {s['page']})" if s.get("page") else "")
                        + f"  \n> {s['excerpt']}"
                        for s in result.sources
                    )
                    extras.append(("📚 Sources (official)", src_lines))
                if result.tool_results:
                    tool_lines = "\n\n".join(
                        f"**{tr.tool_name}** [{tr.status}]  \n{tr.human_readable}"
                        for tr in result.tool_results
                    )
                    extras.append(("🧮 Tool results", tool_lines))
                if result.crag_actions:
                    extras.append(
                        ("🧪 Corrective RAG actions (V3)",
                         "\n".join(f"- {a}" for a in result.crag_actions))
                    )
                if result.errors:
                    extras.append(("⚠️ Errors", "\n".join(f"- {e}" for e in result.errors)))

                for extra_title, extra_body in extras:
                    with st.expander(extra_title):
                        st.markdown(extra_body)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result.answer,
                    "extras": extras,
                })

# ------------------------------------------------------------------ calculators
calc_tab = tabs[1]
fee_calc = FeeCalculator(settings)
date_calc = ProcessingDateCalculator(settings)

c1, c2 = calc_tab.columns(2)

with c1:
    st.subheader("Government Fee Calculator")
    st.caption("Deterministic lookups in the verified fee table "
               "(config/fee_tables.json) - the LLM never invents numbers.")
    fee_category = c1.selectbox(
        "Service", ["passport", "driving_licence", "nadra", "fbr"],
        key="fee_cat",
    )
    attributes = {}
    if fee_category == "passport":
        attributes["pages"] = c1.selectbox("Pages", [36, 72], key="fee_pages")
        attributes["validity_years"] = c1.selectbox(
            "Validity", [5, 10], key="fee_validity")
    elif fee_category == "driving_licence":
        attributes["service_type"] = c1.selectbox(
            "Type", ["learner", "regular", "international"], key="fee_dl_type")
        if attributes["service_type"] in ("regular", "international"):
            attributes["vehicle_category"] = c1.selectbox(
                "Vehicle category", ["car_jeep", "m_cycle", "ltv"],
                key="fee_dl_vehicle")
    elif fee_category == "nadra":
        attributes["service_type"] = c1.selectbox(
            "Type", ["new", "modification", "crc"], key="fee_nadra")
    processing_type = c1.selectbox(
        "Processing", ["normal", "urgent", "executive"], key="fee_proc")
    if c1.button("Calculate fee"):
        with st.spinner("Looking up the official fee table..."):
            result = fee_calc.calculate(
                category=fee_category,
                attributes=attributes or None,
                processing_type=processing_type,
            )
        if result.status == "ok":
            c1.success(result.human_readable)
        else:
            c1.warning(result.human_readable)
        for note in result.notes:
            c1.caption(f"Note: {note}")
        for ref in result.source_refs:
            if ref:
                c1.markdown(f"Official source: {ref}")

with c2:
    st.subheader("Processing-Date Calculator")
    st.caption("Uses officially published durations when available; otherwise "
               "says so honestly (no invented numbers).")
    date_service = c2.selectbox(
        "Service", ["passport", "nadra", "driving_licence"], key="date_svc")
    date_proc = c2.selectbox(
        "Processing type", ["auto (detect)", "normal", "urgent"],
        key="date_proc")
    start_date = c2.date_input(
        "Submission date", value=date.today(), key="date_start")
    use_manual_days = c2.checkbox(
        "I know the expected duration (for services without official times)",
        key="date_manual")
    user_days, counting = None, "working_days"
    if use_manual_days:
        user_days = c2.number_input("Expected duration (days)", 1, 365, 15,
                                    key="date_days")
        counting = c2.radio(
            "Counting", ["working_days", "calendar_days"],
            format_func=lambda v: ("Working days (Mon-Fri, Sat/Sun skipped)"
                                   if v == "working_days"
                                   else "Calendar days (every day counted)"),
            key="date_counting")
    if c2.button("Estimate completion date"):
        with st.spinner("Applying the published rule / calculation..."):
            result = date_calc.estimate(
                service=date_service,
                start_date=start_date,
                processing_type=None if date_proc.startswith("auto")
                else date_proc,
                user_days=int(user_days) if user_days else None,
                counting=counting,
            )
        if result.status == "ok":
            c2.success(result.human_readable)
        else:
            c2.warning(result.human_readable)
        for note in result.notes:
            c2.caption(f"Note: {note}")

# ------------------------------------------------------------------ evaluation
eval_tab = tabs[2]
results_base = resolve_path(settings.paths.results_dir)
runs = sorted(results_base.glob("run_*")) if results_base.exists() else []
if not runs:
    eval_tab.info(
        "No evaluation runs yet. Run the experiments first:\n\n"
        "    python scripts/run_evaluation.py\n\n"
        "Then generate the charts:\n\n"
        "    python scripts/generate_reports.py"
    )
else:
    run_options = {r.name: r for r in reversed(runs)}
    chosen = eval_tab.selectbox(
        "Evaluation run", list(run_options.keys()), key="eval_run")
    run_dir = run_options[chosen]
    summary_file = run_dir / "summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        versions = summary.get("versions", {})
        cols = eval_tab.columns(len(versions) or 1)
        for (version, data), col in zip(versions.items(), cols):
            col.metric(
                f"{version.upper()} correctness",
                data.get("correctness_mean") or "N/A",
                help="Mean LLM-judge score, 1-5",
            )
        eval_tab.markdown(
            f"Judge: **{summary.get('judge_model', 'skipped')}** | "
            f"Recall@{summary.get('recall_k', 5)} | "
            f"run `{summary.get('run_id')}`"
        )
        table_md = run_dir.parent / run_dir.name / "comparison.csv"
        if table_md.exists():
            import pandas as pd

            eval_tab.subheader("Comparison table")
            eval_tab.dataframe(pd.read_csv(table_md), use_container_width=True)
    reports_dir = resolve_path(settings.paths.reports_dir)
    for chart in ("chart_scores.png", "chart_recall.png",
                  "chart_tools_refusals.png"):
        chart_path = reports_dir / chart
        if chart_path.exists():
            eval_tab.image(str(chart_path), caption=chart)
    failure_path = reports_dir / "failure_cases.md"
    if failure_path.exists():
        with eval_tab.expander("Failure cases (lowest judged answers)"):
            eval_tab.markdown(failure_path.read_text(encoding="utf-8"))

# ------------------------------------------------------------------ about
about_tab = tabs[3]
about_tab.markdown(
    f"""
### {settings.project.name}

An **Agentic RAG** assistant for Pakistani government citizen services,
built for CS5004 (Option 1 - AskAgent, Track 3 - Citizen Services Guide)
with a **Corrective RAG** research extension (Yan et al., 2024,
arXiv:2401.15884).

**The four agents (LangGraph)**

1. **Router Agent** - decides: documents / tool / both / out of scope.
2. **Retrieval Agent** - rewrites the question into a search query and
   retrieves the top chunks from FAISS ({len(components.get('store') or [])} indexed).
3. **Tool Agent** - deterministic fee calculator and processing-date
   calculator (official tables only; honest 'unavailable' when unknown).
4. **Answer + Verifier Agent** - writes a cited answer, verifies it against
   the sources, and sends the question back for another search if it is
   not supported (max 2 retries).

**Corpus** - official public guides: passports (DGI&P), NADRA CNIC,
Punjab driving licences (DLIMS), FBR tax registration.

**Full documentation:** RUN_GUIDE.md (step-by-step),
PROJECT_REQUIREMENTS_AUDIT.md (requirement traceability),
docs/ folder (architecture, workflow, CRAG, evaluation, troubleshooting).
"""
)
