# Evaluation Methodology (Part D)

## Research setup

* **Test set:** 30 questions in `data/test_questions.json` —
  18 answerable from documents, 8 requiring tools, 4 unanswerable
  (assignment minimums: ≥8 tool, 4 unanswerable).
* **Versions:**
  * **V1** — plain LLM (same model + temperature as the other versions, no
    corpus, no tools) — `evaluation/baseline.py`
  * **V2** — AskAgent (RAG + 4 agents + tools + verifier)
  * **V3** — AskAgent + Corrective RAG
* **Fairness:** identical prompts and settings for shared components; V2/V3
  differ only in the CRAG step (`settings.corrective_rag.enabled_in_v3`).

## Metric definitions

### Recall@5 (retrieval)
Was at least one expected official source inside the top-5 retrieved
chunks? A hit means: a retrieved `document_id` matches
`expected_source_doc_ids`, **or** an expected keyword phrase appears in the
retrieved document title (robust to id changes while you collect
documents). Reported for V2 and V3; **N/A for V1** (no retrieval exists).

    Recall@5 = (# questions with ≥1 expected source in top-5) / (# questions evaluated)

### Tool accuracy
For the 8 tool questions: the expected tool was called, its status is
`ok`, **and** key result values match `expected_tool_output` (e.g.
`fee_pkr = 15000`, `expected_date = 2026-12-30`). N/A for V1.

### Refusal accuracy
For the 4 unanswerable questions: the answer contains an honest
non-availability phrase (marker list in
`config/evaluation_config.yaml`, implemented in
`src/citations.py::looks_like_refusal`). Refusing correctly scores 1;
inventing an answer scores 0. Applies to all three versions.

### Correctness and faithfulness (LLM judge, 1–5)
* **Correctness** — answer vs the question's reference answer
  (`judge_correctness_prompt`, rubric 5→1 in `src/prompts.py`).
* **Faithfulness** — answer vs the retrieved official sources; honest
  refusals are faithful by definition.
* Judge = the same LLM client at **temperature 0**; every raw judge
  response is stored in the experiment record.
* **Manual validation (assignment):** `scripts/validate_judge.py --sample
  10` → fill your own 1–5 in the CSV → `--compare` produces agreement
  (exact / within ±1 / MAE) for the report.

### Correct handling of the baseline
V1 has no retrieval and no tools, so `recall_at_5` and `tool_accuracy` are
reported as **N/A**, not 0 (`summarize_version(..., supports_retrieval=False,
supports_tools=False)`).

## Experiment procedure

```bash
python scripts/run_evaluation.py --versions v1,v2,v3     # full run
python scripts/run_evaluation.py --run-id run_XXXX --resume   # continue
python scripts/validate_judge.py --sample 10             # judge check
python scripts/generate_reports.py                       # charts
```

* Every finished question is written to
  `evaluation/results/<run_id>/results.jsonl` **immediately** — a crash or
  quota exhaustion never repeats completed API calls (resume safety).
* API failures are logged separately in `errors.jsonl`.
* Judge scoring is itself resumable (only missing scores are computed).

## Outputs

| File | Content |
|---|---|
| `evaluation/results/<run_id>/results.jsonl` | one record per question per version (answer, sources, scores, tools, trace summary) |
| `evaluation/results/<run_id>/summary.json` | all metrics per version + run configuration |
| `evaluation/results/<run_id>/comparison.csv` | metrics × versions table |
| `reports/results_table.md` | the table for the report |
| `reports/chart_scores.png` | correctness + faithfulness bars |
| `reports/chart_recall.png` | Recall@5 bars (V2, V3) |
| `reports/chart_tools_refusals.png` | tool + refusal accuracy bars |
| `reports/failure_cases.md` | 3 lowest-judged answers with full context |
| `reports/judge_validation_report.md` | your judge-vs-human agreement |

## Threats to validity (also in RESEARCH_METHODOLOGY.md)

* Small corpus → retrieval metrics depend on corpus completeness.
* Judge = same model family as the answering model (mitigated by the
  manual 10-question check).
* Reference answers written by the same group that built the system.
* Keyword-based recall matching can over-credit broad titles; keep
  `expected_source_keywords` specific.
