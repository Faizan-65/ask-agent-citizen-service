#!/usr/bin/env python3
"""Validate the LLM judge manually (assignment: 'check the judge yourself
on 10 questions').

Two steps:

1) Create the validation sheet:
       python scripts/validate_judge.py --run-id run_XXXX --sample 10
   This writes reports/judge_validation_sheet.csv with the judge's scores
   and EMPTY human columns.

2) Open the CSV (Excel/Sheets), read each answer yourself and put your own
   1-5 score in the human_score column. Then compare:
       python scripts/validate_judge.py --compare reports/judge_validation_sheet.csv
   Prints exact agreement, mean absolute error and share within +/-1,
   and saves reports/judge_validation_report.md for the report.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.config import resolve_path


def load_run(run_id: Optional[str]) -> Optional[Path]:
    base = resolve_path("evaluation/results")
    if run_id:
        candidate = base / run_id
        return candidate if candidate.exists() else None
    runs = sorted(base.glob("run_*"), key=lambda p: p.name)
    return runs[-1] if runs else None


def build_sheet(run_dir: Path, sample: int, out_csv: Path) -> int:
    questions_path = resolve_path("data/test_questions.json")
    questions = {
        q["id"]: q for q in json.loads(questions_path.read_text(encoding="utf-8"))
    }
    rows: List[Dict] = []
    for record_path in [run_dir / "results.jsonl"]:
        with record_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                judge = record.get("judge") or {}
                correctness = judge.get("correctness") or {}
                if not correctness.get("score"):
                    continue
                question = questions.get(record.get("question_id"), {})
                rows.append({
                    "question_id": record.get("question_id"),
                    "version": record.get("version"),
                    "question": question.get("question", ""),
                    "reference_answer": question.get("expected_answer", ""),
                    "system_answer": (record.get("answer") or "")[:1500],
                    "judge_score_correctness": correctness.get("score"),
                    "judge_justification": correctness.get("justification", ""),
                    "human_score": "",
                    "human_notes": "",
                })
    if not rows:
        print("No judged correctness scores found - run the evaluation "
              "with the judge enabled first.")
        return 1
    rows = rows[:sample]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_csv}")
    print("Next: fill the human_score column (1-5) yourself, then run:")
    print(f"  python scripts/validate_judge.py --compare {out_csv}")
    return 0


def compare(path: Path, out_md: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r.get("human_score", "").strip()]
    if not rows:
        print("No human scores found in the sheet - fill human_score first.")
        return 1
    judge_vals: List[float] = []
    human_vals: List[float] = []
    for row in rows:
        try:
            judge_vals.append(float(row["judge_score_correctness"]))
            human_vals.append(float(row["human_score"]))
        except (KeyError, ValueError):
            continue
    if not judge_vals:
        print("Could not parse any (judge, human) score pairs.")
        return 1
    pairs = list(zip(judge_vals, human_vals))
    exact = sum(1 for j, h in pairs if j == h)
    within1 = sum(1 for j, h in pairs if abs(j - h) <= 1)
    mae = statistics.mean(abs(j - h) for j, h in pairs)
    report = [
        "# Judge validation report",
        "",
        f"- Judged answers checked by a human: **{len(pairs)}**",
        f"- Exact agreement (same score): **{exact}/{len(pairs)} "
        f"({exact / len(pairs):.0%})**",
        f"- Agreement within +/-1 point: **{within1}/{len(pairs)} "
        f"({within1 / len(pairs):.0%})**",
        f"- Mean absolute error: **{mae:.2f}** points",
        "",
        "Interpretation: the judge is acceptable for the project when "
        "agreement within +/-1 is high (about 80% or more). Disagreements "
        "usually come from vague reference answers - improve "
        "data/test_questions.json and re-score if needed.",
        "",
        "| Question | Version | Judge | Human |",
        "|---|---|---|---|",
    ]
    for (j, h), row in zip(pairs, rows):
        report.append(
            f"| {row.get('question_id')} | {row.get('version')} | {j:g} | {h:g} |"
        )
    out_md.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nSaved: {out_md}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--sample", type=int, default=10)
    parser.add_argument("--compare", default=None,
                        help="path to the filled validation sheet")
    args = parser.parse_args(argv)

    if args.compare:
        return compare(Path(args.compare),
                       resolve_path("reports") / "judge_validation_report.md")

    run_dir = load_run(args.run_id)
    if run_dir is None:
        print("No evaluation run found - run scripts/run_evaluation.py first.")
        return 1
    out_csv = resolve_path("reports") / "judge_validation_sheet.csv"
    return build_sheet(run_dir, args.sample, out_csv)


if __name__ == "__main__":
    sys.exit(main())
