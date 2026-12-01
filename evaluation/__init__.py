"""Evaluation package (assignment Part D).

Modules:
    result_store - resume-safe JSONL storage of every experiment record
    metrics      - Recall@k, tool accuracy, refusal accuracy, summaries
    judge        - LLM judge for correctness and faithfulness (1-5 rubric)
    baseline     - V1: the LLM alone
    runner       - V2/V3 execution through the AskAgent workflow
    evaluate     - orchestrator (CLI entry: scripts/run_evaluation.py)
"""
