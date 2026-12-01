"""Router + Tool Agent tests (keyword fallback, LLM routing, arg extraction)."""
from src.router_agent import keyword_route, route
from src.tool_agent import build_tool_spec, run_tools


def test_keyword_route_documents():
    decision = keyword_route("How do I apply for a new CNIC with NADRA?")
    assert decision.needs_documents and not decision.out_of_scope
    assert decision.service == "nadra"
    assert not decision.needs_tool


def test_keyword_route_out_of_scope():
    decision = keyword_route("What is the weather in Murree this weekend?")
    assert decision.out_of_scope
    assert not decision.needs_documents


def test_keyword_route_fee_tool():
    decision = keyword_route("What is the fee for a 36-page 5-year passport?")
    assert decision.needs_tool
    assert decision.tool_name == "fee_calculator"
    assert decision.service == "passport"


def test_keyword_route_date_tool():
    decision = keyword_route(
        "If I submit my passport application on 2026-12-01, when will it be ready?")
    assert decision.needs_tool
    assert decision.tool_name == "processing_date_calculator"


def test_llm_route_honored_when_available(fake_llm):
    llm = fake_llm(route_json={"needs_documents": True, "needs_tool": True,
                              "tool_name": "fee_calculator",
                              "out_of_scope": False,
                              "service": "driving_licence",
                              "reason": "llm knows"})
    decision = route("any question", llm)
    assert decision.decided_by == "llm"
    assert decision.needs_tool and decision.service == "driving_licence"


def test_route_falls_back_without_llm():
    decision = route("passport fee?", None)
    assert decision.decided_by == "keyword"


def test_build_tool_spec_extracts_arguments():
    spec = build_tool_spec(
        "What is the fee for a 36-page 5-year passport with urgent processing?")
    assert spec["service"] == "passport"
    assert spec["pages"] == 36
    assert spec["validity_years"] == 5
    assert spec["processing_type"] == "urgent"
    assert spec["wants_fee"] and not spec["wants_date"]


def test_build_tool_spec_date_question():
    spec = build_tool_spec(
        "I submitted my passport application on 15 March 2026. How long until "
        "it is ready with normal processing?")
    assert spec["service"] == "passport"
    assert spec["start_date"] is not None
    assert spec["wants_date"]


def test_run_tools_fee(settings):
    from src.schemas import RoutingDecision

    routing = RoutingDecision(needs_tool=True, tool_name="fee_calculator",
                              service="passport")
    results = run_tools(
        "What is the fee for a 36-page 5-year passport with urgent processing?",
        routing, settings, llm=None)
    assert len(results) == 1
    assert results[0].status == "ok"
    assert results[0].result["fee_pkr"] == 15000


def test_run_tools_date(settings):
    from src.schemas import RoutingDecision

    routing = RoutingDecision(needs_tool=True,
                              tool_name="processing_date_calculator",
                              service="passport")
    results = run_tools(
        "Submitted my normal passport application on 2026-12-01. When will it "
        "be ready?", routing, settings, llm=None)
    assert results[0].status == "ok"
    assert results[0].result["expected_date"] == "2026-12-30"


def test_run_tools_skipped_when_routing_says_no(settings):
    from src.schemas import RoutingDecision

    routing = RoutingDecision(needs_tool=False)
    assert run_tools("what is this", routing, settings) == []
