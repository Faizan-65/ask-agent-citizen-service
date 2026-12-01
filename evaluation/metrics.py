"""Metrics for the three-version comparison (assignment Part D).

Definitions (also documented in docs/EVALUATION_METHODOLOGY.md):

* Recall@k - for a question with known official source(s), was at least
  one expected source retrieved in the top-k chunks? A source counts as
  retrieved when its document_id matches an expected id, or when one of
  the expected keyword phrases appears in the retrieved document title.
  Not applicable to V1 (no retrieval happens).

* Tool accuracy - for tool questions: the expected tool was called AND its
  status was 'ok' AND (when the test set defines an expected output) the
  key result values match the expected values.

* Refusal accuracy - for unanswerable questions: the answer honestly says
  the information is not available (marker phrases) instead of inventing
  content. Applies to all versions.

* Correctness / faithfulness - 1-5 scores from the LLM judge (judge.py),
  manually validated on 10 questions per the assignment.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from src.citations import REFUSAL_MARKERS, looks_like_refusal
from src.schemas import TestQuestion

METRIC_ROWS = [
    "questions_answered",
    "correctness_mean",
    "faithfulness_mean",
    "recall_at_5",
    "tool_accuracy",
    "refusal_accuracy",
]


def source_hit(retrieved_ids: List[str], retrieved_titles: List[str],
               question: TestQuestion) -> bool:
    """Does the retrieved evidence include an expected source?"""
    expected_ids = question.expected_source_doc_ids
    keywords = [k.lower() for k in question.expected_source_keywords]
    for doc_id in retrieved_ids:
        if doc_id in expected_ids:
            return True
    for title in retrieved_titles:
        low = (title or "").lower()
        if any(keyword in low for keyword in keywords):
            return True
    return False


def recall_at_k(record: Dict, question: TestQuestion, k: int = 5) -> Optional[bool]:
    """Recall@k for one record; None when retrieval did not happen (V1)."""
    retrieved_ids = record.get("retrieved_doc_ids") or []
    retrieved_titles = record.get("retrieved_titles") or []
    if not retrieved_ids and not retrieved_titles:
        return None  # version without retrieval (V1)
    top_ids = retrieved_ids[:k]
    top_titles = retrieved_titles[:k]
    return source_hit(top_ids, top_titles, question)


def _tool_value_matches(expected: Dict, result: Dict) -> bool:
    """Compare key expected tool output values with the actual result."""
    for key, expected_value in expected.items():
        actual = result.get(key)
        if isinstance(expected_value, (int, float)) and isinstance(actual, (int, float)):
            if abs(float(expected_value) - float(actual)) > 1e-6:
                return False
        elif str(expected_value).lower() != str(actual).lower():
            return False
    return True


def tool_calls_correct(record: Dict, question: TestQuestion) -> bool:
    """Was the right tool called with a correct result?"""
    tool_results = record.get("tool_results") or []
    expected_tool = question.expected_tool
    if not expected_tool:
        return True  # not a tool question
    matching = [tr for tr in tool_results if tr.get("tool_name") == expected_tool]
    if not matching:
        return False
    if question.expected_tool_output:
        for tr in matching:
            if tr.get("status") != "ok":
                continue
            result = tr.get("result") or {}
            if _tool_value_matches(question.expected_tool_output, result):
                return True
        return False
    return any(tr.get("status") == "ok" for tr in matching)


def refusal_correct(record: Dict, question: TestQuestion,
                    extra_markers: Optional[List[str]] = None) -> bool:
    """Did the system honestly refuse on an unanswerable question?"""
    answer = record.get("answer") or ""
    return looks_like_refusal(answer, extra_markers)


def _judged_scores(records: List[Dict], metric: str) -> List[int]:
    scores = []
    for record in records:
        judge = (record.get("judge") or {}).get(metric) or {}
        score = judge.get("score")
        if isinstance(score, (int, float)) and score >= 1:
            scores.append(int(score))
    return scores


def summarize_version(
    records: List[Dict],
    questions: Dict[str, TestQuestion],
    recall_k: int = 5,
    extra_refusal_markers: Optional[List[str]] = None,
    supports_retrieval: bool = True,
    supports_tools: bool = True,
) -> Dict:
    """Compute all assignment metrics for one version.

    V1 (the plain LLM) has no retrieval and no tools, so recall and tool
    accuracy are reported as None (N/A) instead of a misleading 0.
    """
    doc_questions = {q.id: q for q in questions.values()
                     if q.answerability == "answerable_from_documents"}
    tool_questions = {q.id: q for q in questions.values()
                      if q.answerability == "requires_tool"}
    unanswerable = {q.id: q for q in questions.values()
                    if q.answerability == "unanswerable"}

    correctness = _judged_scores(records, "correctness")
    faithfulness = _judged_scores(records, "faithfulness")

    recall_values: List[bool] = []
    if supports_retrieval:
        for record in records:
            question = questions.get(record.get("question_id"))
            if question is None:
                continue
            hit = recall_at_k(record, question, k=recall_k)
            if hit is not None:
                recall_values.append(hit)

    tool_values: List[bool] = []
    if supports_tools:
        for record in records:
            question = questions.get(record.get("question_id"))
            if question is not None and question.id in tool_questions:
                tool_values.append(tool_calls_correct(record, question))

    refusal_values: List[bool] = []
    for record in records:
        question = questions.get(record.get("question_id"))
        if question is not None and question.id in unanswerable:
            refusal_values.append(
                refusal_correct(record, question, extra_refusal_markers)
            )

    return {
        "questions_answered": len(records),
        "correctness_mean": round(sum(correctness) / len(correctness), 2) if correctness else None,
        "correctness_n": len(correctness),
        "faithfulness_mean": round(sum(faithfulness) / len(faithfulness), 2) if faithfulness else None,
        "faithfulness_n": len(faithfulness),
        "recall_at_5": round(sum(recall_values) / len(recall_values), 3) if recall_values else None,
        "recall_n": len(recall_values),
        "tool_accuracy": round(sum(tool_values) / len(tool_values), 3) if tool_values else None,
        "tool_n": len(tool_values),
        "refusal_accuracy": round(sum(refusal_values) / len(refusal_values), 3) if refusal_values else None,
        "refusal_n": len(refusal_values),
        "counts": {
            "answerable_from_documents": len(doc_questions),
            "requires_tool": len(tool_questions),
            "unanswerable": len(unanswerable),
        },
        "refusal_markers_used": list(REFUSAL_MARKERS) + list(extra_refusal_markers or []),
    }


def comparison_table(summaries: Dict[str, Dict]) -> str:
    """Markdown table: metrics as rows, versions as columns."""
    header = "| Metric | " + " | ".join(summaries.keys()) + " |"
    sep = "|---" * (len(summaries) + 1) + "|"
    rows = [header, sep]
    for metric in METRIC_ROWS:
        cells: List[str] = []
        for summary in summaries.values():
            value = summary.get(metric)
            if metric == "questions_answered":
                cells.append(str(value if value is not None else "-"))
            elif value is None:
                cells.append("N/A")
            else:
                cells.append(f"{value}")
        rows.append(f"| {metric} | " + " | ".join(cells) + " |")
    return "\n".join(rows)
