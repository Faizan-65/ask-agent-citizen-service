#!/usr/bin/env python3
"""Render the system architecture diagram (docs/ARCHITECTURE_DIAGRAM.png)
with the system graphviz `dot` binary. Re-run any time the architecture
changes - the diagram is generated from this script, not drawn by hand.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DOT = r"""
digraph architecture {
  rankdir=TB;
  graph [fontname="Helvetica", fontsize=12, compound=true, nodesep=0.3, ranksep=0.45];
  node  [fontname="Helvetica", fontsize=10, shape=box, style="rounded,filled", margin="0.16,0.09"];
  edge  [fontname="Helvetica", fontsize=9, color="#555555"];

  user [label="Citizen / student", fillcolor="#f0f0f0"];
  ui   [label="Streamlit app (app.py)\nchat + calculators + evaluation", fillcolor="#dce9f7"];

  subgraph cluster_flow {
    label="LangGraph workflow - src/graph.py (shared AppState, retry counter <= 2)";
    fontsize=12; style="rounded"; color="#d79b00";
    router [label="1. Router Agent\nrouter_agent.py", fillcolor="#fff2cc"];
    retr   [label="2. Retrieval Agent\nretrieval_agent.py\nrewrite + top-k", fillcolor="#fff2cc"];
    crag   [label="Corrective RAG (V3)\ncorrective_rag.py\ngrade -> rewrite -> re-query", fillcolor="#f8cecc"];
    tool   [label="3. Tool Agent\ntool_agent.py\nfee + date calculators", fillcolor="#fff2cc"];
    answer [label="4. Answer + Verifier\nanswer_verifier_agent.py\ncited answer + checks", fillcolor="#fff2cc"];
    router -> retr;
    router -> tool;
    router -> answer [style=dashed, label=" neither"];
    retr -> crag;
    retr -> tool [label=" tool too"];
    crag -> answer;
    tool -> answer;
    answer -> answer [label=" retry\n(max 2)", style=dashed];
  }

  subgraph cluster_rag {
    label="RAG storage - Part A";
    fontsize=12; style="rounded"; color="#2d7600";
    corpus [label="Official corpus\ndata/raw_documents\nmetadata.csv", fillcolor="#d5e8d4"];
    emb    [label="Embeddings\nall-MiniLM-L6-v2 (CPU)", fillcolor="#d5e8d4"];
    faiss  [label="FAISS index\nvector_store/", fillcolor="#d5e8d4"];
    corpus -> emb [label=" build_index.py"];
    emb -> faiss;
  }

  llm    [label="LLM client (src/llm_client.py)\nGemini | Groq | Ollama\ncache + retries + offline mode", fillcolor="#e1d5e7"];
  tables [label="Verified rule tables\nfee_tables.json\nservice_rules.json", fillcolor="#d5e8d4"];
  judge  [label="Evaluation (Part D)\nV1 / V2 / V3 + LLM judge\nresume-safe runs", fillcolor="#dae8fc"];

  user -> ui;
  ui -> router [label=" question (V2 or V3)"];
  router -> ui [style=dashed, label=" out of scope: decline"];
  answer -> ui [label=" FinalResult: answer +\ncitations + agent trace"];
  retr -> faiss [dir=both, label=" search"];
  tool -> tables [label=" lookups"];
  llm -> router [style=dashed];
  llm -> answer [style=dashed];
  judge -> ui [label=" dashboard"];
}
"""



def main() -> int:
    import shutil
    import subprocess

    docs_dir = Path(__file__).resolve().parents[1] / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    out = docs_dir / "ARCHITECTURE_DIAGRAM.png"
    if shutil.which("dot") is None:
        print("The graphviz 'dot' program was not found. Install it from "
              "https://graphviz.org/download/ and re-run this script.")
        dot_path = docs_dir / "ARCHITECTURE_DIAGRAM.dot"
        dot_path.write_text(DOT, encoding="utf-8")
        print(f"DOT source saved instead: {dot_path}")
        return 1
    subprocess.run(["dot", "-Tpng", "-Gdpi=110", "-o", str(out)],
                   input=DOT, text=True, check=True, timeout=60)
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
