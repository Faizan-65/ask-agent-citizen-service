"""Evaluation system tests: metrics, judge, resume-safe store."""
import json

from evaluation.judge import Judge
from evaluation.metrics import (
    _judged_scores,
    refusal_correct,
    recall_at_k,
    summarize_version,
    tool_calls_correct,
)
from evaluation.result_store import ResultStore, create_run
from src.schemas import TestQuestion


def _question(**overrides):
    base = dict(
        id="Q01", question="fee?", category="passport",
        answerability="requires_tool",
        expected_answer="Rs 15000",
        expected_source_doc_ids=["PASS-01"],
        expected_tool="fee_calculator",
        expected_tool_output={"fee_pkr": 15000},
    )
    base.update(overrides)
    return TestQuestion(**base)


def test_recall_hit_by_document_id():
    question = _question()
    record = {"retrieved_doc_ids": ["DL-01", "PASS-01"],
              "retrieved_titles": ["DLIMS", "Passport"]}
    assert recall_at_k(record, question, k=5) is True


def test_recall_hit_by_title_keyword():
    question = _question(expected_source_doc_ids=[], expected_source_keywords=["passport"])
    record = {"retrieved_doc_ids": ["X-09"],
              "retrieved_titles": ["Ordinary Passport Fee Table"]}
    assert recall_at_k(record, question, k=5) is True


def test_recall_miss_and_cutoff():
    question = _question(expected_source_doc_ids=["PASS-01"])
    record = {"retrieved_doc_ids": ["DL-01", "DL-02"],
              "retrieved_titles": ["DLIMS fee", "DLIMS how"]}
    assert recall_at_k(record, question, k=5) is False
    # expected source ranked 3rd but k=2 -> miss
    record2 = {"retrieved_doc_ids": ["DL-01", "DL-02", "PASS-01"],
               "retrieved_titles": ["a", "b", "passport"]}
    assert recall_at_k(record2, question, k=2) is False
    assert recall_at_k(record2, question, k=3) is True


def test_recall_not_applicable_for_v1():
    question = _question()
    assert recall_at_k({}, question, k=5) is None


def test_tool_correct_with_expected_output():
    question = _question(expected_tool_output={"fee_pkr": 15000})
    record = {"tool_results": [{"tool_name": "fee_calculator", "status": "ok",
                                "result": {"fee_pkr": 15000}}]}
    assert tool_calls_correct(record, question)
    record["tool_results"][0]["result"]["fee_pkr"] = 9000
    assert not tool_calls_correct(record, question)


def test_tool_incorrect_when_wrong_tool():
    question = _question()
    record = {"tool_results": [{"tool_name": "processing_date_calculator",
                                "status": "ok", "result": {}}]}
    assert not tool_calls_correct(record, question)


def test_refusal_detection():
    question = _question(answerability="unanswerable", expected_tool=None)
    good = {"answer": "This information is not contained in the collected "
                      "official documents."}
    bad = {"answer": "The passport fee for babies is Rs 4,500 [1]."}
    assert refusal_correct(good, question)
    assert not refusal_correct(bad, question)


def test_summarize_version_numbers():
    questions = {
        "Q01": _question(),
        "Q02": _question(id="Q02", answerability="unanswerable",
                         expected_tool=None),
    }
    records = [
        {"question_id": "Q01", "version": "v2",
         "answer": "Fee is Rs 15,000 [1].",
         "retrieved_doc_ids": ["PASS-01"], "retrieved_titles": ["Passport fee"],
         "tool_results": [{"tool_name": "fee_calculator", "status": "ok",
                           "result": {"fee_pkr": 15000}}],
         "judge": {"correctness": {"score": 5}, "faithfulness": {"score": 4}}},
        {"question_id": "Q02", "version": "v2",
         "answer": "I could not find this information.",
         "retrieved_doc_ids": [], "retrieved_titles": [],
         "tool_results": [],
         "judge": {"correctness": {"score": 4}, "faithfulness": {"score": 5}}},
    ]
    summary = summarize_version(records, questions)
    assert summary["questions_answered"] == 2
    assert summary["correctness_mean"] == 4.5
    assert summary["faithfulness_mean"] == 4.5
    assert summary["recall_at_5"] == 1.0
    assert summary["tool_accuracy"] == 1.0
    assert summary["refusal_accuracy"] == 1.0
    assert summary["counts"]["requires_tool"] == 1


def test_result_store_resume(tmp_path):
    _run_id, run_dir = create_run(tmp_path, run_id="run_test")
    store = ResultStore(run_dir)
    store.save({"version": "v2", "question_id": "Q01", "answer": "x"})
    assert store.has("v2", "Q01")
    # simulate restart: a fresh store over the same directory
    store2 = ResultStore(run_dir)
    assert store2.has("v2", "Q01")
    assert not store2.has("v2", "Q02")
    assert len(store2.records_for("v2")) == 1


def test_result_store_update_judge_persists(tmp_path):
    _run_id, run_dir = create_run(tmp_path, run_id="run_judge")
    store = ResultStore(run_dir)
    store.save({"version": "v3", "question_id": "Q01", "answer": "x"})
    store.update_judge("v3", "Q01", "correctness",
                       {"score": 4, "justification": "ok"})
    store2 = ResultStore(run_dir)
    record = store2.records_for("v3")[0]
    assert record["judge"]["correctness"]["score"] == 4


def test_judge_clamp_and_parse(fake_llm):
    judge = Judge(None)
    assert Judge._clamp("4.6") == 5
    assert Judge._clamp(0) == 1
    assert Judge._clamp("bad") == 0

    good_llm = fake_llm(judge_score=4)
    judge2 = Judge(good_llm)
    score = judge2.score_correctness("q", "ref", "ans")
    assert score.score == 4 and not score.parse_error

    class BadLLM(fake_llm):
        def generate(self, prompt, *args, **kwargs):
            return "I cannot answer that in JSON."

    judge3 = Judge(BadLLM())
    score = judge3.score_correctness("q", "ref", "ans")
    assert score.parse_error and score.score == 0
