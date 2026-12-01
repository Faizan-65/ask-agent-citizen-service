#!/usr/bin/env python3
"""Generate the report charts and tables from an evaluation run (Part D).

Reads evaluation/results/<run>/summary.json (+ results.jsonl) and writes:

    reports/results_table.md            (also written by evaluate.py)
    reports/chart_scores.png            correctness & faithfulness bars
    reports/chart_recall.png            Recall@5 bars (V2, V3)
    reports/chart_tools_refusals.png    tool accuracy + refusal accuracy

    python scripts/generate_reports.py [run_id]
"""
from __future__ import annotations

import argparse
import json
import sys
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import resolve_path

VERSION_LABELS = {"v1": "V1\nLLM alone", "v2": "V2\nAskAgent",
                  "v3": "V3\nAskAgent + CRAG"}
VERSION_COLORS = {"v1": "#9e9e9e", "v2": "#1f77b4", "v3": "#2ca02c"}


def find_run_dir(preferred: Optional[str]) -> Optional[Path]:
    base = resolve_path("evaluation/results")
    if not base.exists():
        return None
    if preferred:
        candidate = base / preferred
        return candidate if (candidate / "summary.json").exists() else None
    runs = sorted(
        (p for p in base.glob("run_*") if (p / "summary.json").exists()),
        key=lambda p: p.name,
    )
    return runs[-1] if runs else None


def _annotate_bars(ax, bars) -> None:
    for bar in bars:
        height = bar.get_height()
        if height is None or height == 0:
            label = ""
        else:
            label = f"{height:g}"
        ax.annotate(
            label,
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=9,
        )


def chart_scores(summary: Dict, out: Path) -> None:
    versions = [v for v in ("v1", "v2", "v3") if v in summary["versions"]]
    correctness = [summary["versions"][v].get("correctness_mean") or 0 for v in versions]
    faithfulness = [summary["versions"][v].get("faithfulness_mean") or 0 for v in versions]
    x = range(len(versions))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    bars1 = ax.bar([i - width / 2 for i in x], correctness, width,
                   label="Correctness (1-5)", color="#1f77b4")
    bars2 = ax.bar([i + width / 2 for i in x], faithfulness, width,
                   label="Faithfulness (1-5)", color="#ff7f0e")
    ax.set_xticks(list(x))
    ax.set_xticklabels([VERSION_LABELS.get(v, v) for v in versions])
    ax.set_ylim(0, 5.5)
    ax.set_ylabel("LLM judge score (mean)")
    ax.set_title("Answer quality: V1 vs V2 vs V3")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _annotate_bars(ax, bars1)
    _annotate_bars(ax, bars2)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def chart_recall(summary: Dict, out: Path) -> None:
    versions = [v for v in ("v2", "v3") if v in summary["versions"]]
    values = [summary["versions"][v].get("recall_at_5") for v in versions]
    if all(v is None for v in values):
        return
    fig, ax = plt.subplots(figsize=(5.5, 4.2), constrained_layout=True)
    bars = ax.bar(
        [VERSION_LABELS.get(v, v) for v in versions],
        [(v or 0) for v in values],
        color=[VERSION_COLORS[v] for v in versions],
    )
    ax.set_ylim(0, 1.15)
    ax.set_ylabel(f"Recall@{summary.get('recall_k', 5)}")
    ax.set_title("Retrieval: correct source retrieved (top-5)")
    ax.grid(axis="y", alpha=0.3)
    _annotate_bars(ax, bars)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def chart_tools_refusals(summary: Dict, out: Path) -> None:
    versions = [v for v in ("v1", "v2", "v3") if v in summary["versions"]]
    tool = [summary["versions"][v].get("tool_accuracy") for v in versions]
    refusal = [summary["versions"][v].get("refusal_accuracy") for v in versions]
    if all(v is None for v in tool + refusal):
        return
    x = range(len(versions))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    bars1 = ax.bar([i - width / 2 for i in x],
                   [(v or 0) for v in tool], width,
                   label="Tool accuracy", color="#2ca02c")
    bars2 = ax.bar([i + width / 2 for i in x],
                   [(v or 0) for v in refusal], width,
                   label="Refusal accuracy (unanswerable questions)",
                   color="#d62728")
    ax.set_xticks(list(x))
    ax.set_xticklabels([VERSION_LABELS.get(v, v) for v in versions])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Accuracy")
    ax.set_title("Tools and honest refusals")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _annotate_bars(ax, bars1)
    _annotate_bars(ax, bars2)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_id", nargs="?", default=None)
    args = parser.parse_args(argv)

    run_dir = find_run_dir(args.run_id)
    if run_dir is None:
        print("No evaluation run found. First run:  python scripts/run_evaluation.py")
        return 1
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    reports_dir = resolve_path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using run: {run_dir.name} (judge: {summary.get('judge_model')})")

    table_src = run_dir.parent / run_dir.name / "summary.json"  # noqa: F841
    chart_scores(summary, reports_dir / "chart_scores.png")
    print("wrote chart_scores.png")
    chart_recall(summary, reports_dir / "chart_recall.png")
    print("wrote chart_recall.png")
    chart_tools_refusals(summary, reports_dir / "chart_tools_refusals.png")
    print("wrote chart_tools_refusals.png")
    print(f"\nAll charts saved in: {reports_dir}")
    print("Copy these into your report (report/ folder) and the presentation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
