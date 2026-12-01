"""LangGraph workflow tests: full runs, routing branches, retries, cap."""
from src.schemas import RoutingDecision


def test_v2_document_question_full_flow(workflow_factory, fake_llm, retriever):
    llm = fake_llm()
    workflow = workflow_factory(llm, retriever)
    result = workflow.ask("How much is the fee for a 36-page 5-year passport?",
                          version="v2")
    assert result.version == "v2"
    assert result.answer
    assert "[1]" in result.answer  # citation present
    nodes = [step.node for step in result.trace]
    assert "router" in nodes
    assert "retrieval" in nodes
    assert "verifier" in nodes
    assert result.verification_supported is True
    assert not result.refusal
    assert result.sources, "sources must be attached to the final result"


def test_v2_out_of_scope_declined(workflow_factory, retriever):
    workflow = workflow_factory(None, retriever)  # keyword router fallback
    result = workflow.ask("What is the weather in Karachi tomorrow?",
                          version="v2")
    assert result.refusal
    assert "Pakistan Citizen Services Assistant" in result.answer


def test_v2_tool_question_runs_calculator(workflow_factory, retriever):
    workflow = workflow_factory(None, retriever)
    result = workflow.ask(
        "What is the fee for a 36-page 5-year passport with urgent processing?",
        version="v2")
    tool_names = [tr.tool_name for tr in result.tool_results]
    assert "fee_calculator" in tool_names
    fee_result = next(tr for tr in result.tool_results
                      if tr.tool_name == "fee_calculator")
    assert fee_result.status == "ok"
    assert fee_result.result["fee_pkr"] == 15000


def test_v2_verifier_retry_once(workflow_factory, fake_llm, retriever):
    llm = fake_llm(verify_sequence=[
        {"supported": False, "issues": ["fee not cited properly"],
         "retry_hint": "official passport fee table 36 pages"},
        {"supported": True, "issues": [], "retry_hint": None},
    ])
    workflow = workflow_factory(llm, retriever)
    result = workflow.ask("passport fee for 36 pages?", version="v2")
    assert result.retries_used == 1
    queries = result.queries_used
    assert any("official passport fee table" in q for q in queries)


def test_v2_retry_cap_at_two(workflow_factory, fake_llm, retriever):
    llm = fake_llm(verify_sequence=[
        {"supported": False, "issues": ["unsupported claim"],
         "retry_hint": "another query"},
    ])  # cycles the same unsupported verdict forever
    workflow = workflow_factory(llm, retriever)
    result = workflow.ask("some passport question", version="v2")
    assert result.retries_used == 2  # assignment: at most 2 retries
    assert "could still not be fully confirmed" in result.answer


def test_v3_runs_crag_actions(workflow_factory, fake_llm, retriever):
    llm = fake_llm()
    workflow = workflow_factory(llm, retriever)
    result = workflow.ask("passport fee for a 36-page 5-year passport",
                          version="v3")
    assert result.meta.get("crag_enabled") is True
    assert result.crag_actions, "CRAG actions must be recorded for V3"
    assert any("CRAG graded" in action for action in result.crag_actions)


def test_offline_mode_extractive_answer(workflow_factory, retriever):
    # llm=None -> keyword router + extractive answer from retrieved chunks
    workflow = workflow_factory(None, retriever)
    result = workflow.ask("What is the passport fee?", version="v2")
    assert result.extractive_only
    assert result.sources


def test_routing_decision_missing_is_safe(workflow_factory, retriever):
    workflow = workflow_factory(None, retriever)
    result = workflow.ask("", version="v2")
    # empty question must not crash - some graceful final answer
    assert result.answer


def test_declined_routing_still_finalizes(workflow_factory, fake_llm, retriever):
    class OutOfScopeLLM(fake_llm):
        def __init__(self):
            super().__init__(route_json={
                "needs_documents": False, "needs_tool": False,
                "tool_name": None, "out_of_scope": True,
                "service": None, "reason": "not our domain",
            })

    workflow = workflow_factory(OutOfScopeLLM(), retriever)
    result = workflow.ask("tell me a joke", version="v2")
    assert result.refusal
    assert result.routing.out_of_scope is True
