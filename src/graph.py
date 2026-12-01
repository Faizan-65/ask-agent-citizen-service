"""LangGraph workflow: the four agents wired together (assignment Part B).

Graph shape (V2, standard AskAgent):

    START -> router --out of scope--> decline -> END
                  |--documents needed--> retrieval --tool needed?--> tool -> answer
                  |--tool only----------------------^            answer
                  |--neither----------------------> answer
    answer -> verifier --supported--> finalize -> END
                    |--not supported, retries left--> retrieval (query from retry_hint)
                    |--retries exhausted------------> finalize (with warnings)

V3 adds Corrective RAG inside the retrieval step (src/corrective_rag.py):
retrieve -> grade -> rewrite+re-retrieve when evidence is poor -> answer.

The shared state is a TypedDict (``AppState``); every node returns only the
keys it changes. Each node appends a TraceStep so the UI can show the
agent activity, and every LLM failure degrades gracefully into the trace
instead of crashing the run.
"""
from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.answer_verifier_agent import generate_answer, verify_answer
from src.config import Settings
from src.corrective_rag import CorrectiveRetriever
from src.citations import build_source_list, looks_like_refusal
from src.llm_client import BaseLLM
from src.logging_config import get_logger
from src.retrieval import Retriever, VectorStoreEmptyError
from src.retrieval_agent import retrieve_for_question
from src.router_agent import route
from src.schemas import (
    FinalResult,
    RoutingDecision,
    TraceStep,
    VerifierDecision,
)
from src.tool_agent import run_tools

logger = get_logger("graph")


class AppState(TypedDict, total=False):
    question: str
    version: str  # v2 | v3
    routing: Optional[RoutingDecision]
    chunks: List[Any]
    tool_results: List[Any]
    answer: str
    extractive_only: bool
    verification: Optional[VerifierDecision]
    retry_count: int
    trace: List[TraceStep]
    errors: List[str]
    queries_used: List[str]
    crag_actions: List[str]
    final: Optional[FinalResult]


def _trace(state: AppState, node: str, message: str, **detail) -> List[TraceStep]:
    steps = list(state.get("trace", []))
    steps.append(TraceStep(node=node, message=message, detail=detail))
    return steps


class AskAgentWorkflow:
    """Builds and runs the AskAgent LangGraph for V2 and V3."""

    def __init__(
        self,
        settings: Settings,
        llm: Optional[BaseLLM],
        retriever: Optional[Retriever],
    ):
        self.settings = settings
        self.llm = llm
        self.retriever = retriever
        self.crag = (
            CorrectiveRetriever(retriever, settings.corrective_rag, llm)
            if retriever is not None
            else None
        )
        self._compiled: Dict[str, Any] = {}

    # ------------------------------------------------------- nodes
    def node_router(self, state: AppState) -> Dict[str, Any]:
        question = state["question"]
        try:
            decision = route(question, self.llm, self.settings)
        except Exception as exc:  # ultra-defensive: never crash the run
            logger.error("Router crashed: %s", exc)
            decision = RoutingDecision(
                needs_documents=True, reason=f"Router error: {exc}",
                decided_by="keyword",
            )
            return {
                "routing": decision,
                "errors": state.get("errors", []) + [f"router: {exc}"],
                "trace": _trace(state, "router",
                                f"Router error, defaulting to document search: {exc}"),
            }
        summary = (
            "out of scope - politely declining"
            if decision.out_of_scope
            else f"documents={decision.needs_documents}, "
                 f"tool={decision.tool_name or 'none'} ({decision.reason})"
        )
        return {
            "routing": decision,
            "trace": _trace(
                state, "router",
                f"Routing decision ({decision.decided_by}): {summary}",
            ),
        }

    def node_decline(self, state: AppState) -> Dict[str, Any]:
        answer = (
            "I am the Pakistan Citizen Services Assistant. I can help with "
            "questions about Pakistani passports (DGI&P), NADRA CNIC cards, "
            "Punjab driving licences (DLIMS) and FBR tax registration. "
            "Your question seems to be about something else, so I will not "
            "try to answer it. Please ask me about one of these services."
        )
        routing = state.get("routing") or RoutingDecision()
        final = FinalResult(
            question=state["question"],
            answer=answer,
            version=state.get("version", "v2"),
            routing=routing,
            sources=[],
            trace=_trace(state, "decline",
                         "Question politely declined as out of scope."),
            retries_used=state.get("retry_count", 0),
            refusal=True,
            extractive_only=True,
        )
        return {"answer": answer, "final": final}

    def node_retrieval(self, state: AppState) -> Dict[str, Any]:
        question = state["question"]
        version = state.get("version", "v2")
        retry_count = state.get("retry_count", 0)
        errors: List[str] = list(state.get("errors", []))
        queries: List[str] = list(state.get("queries_used", []))
        trace = list(state.get("trace", []))
        crag_actions: List[str] = list(state.get("crag_actions", []))
        chunks: List[Any] = []

        verification = state.get("verification")
        retry_hint = None
        if verification is not None and verification.retry_hint:
            retry_hint = verification.retry_hint

        if self.retriever is None:
            errors.append("retrieval: vector store/retriever not available")
            trace.append(TraceStep(
                node="retrieval",
                message="No index available - build it with "
                        "python scripts/build_index.py. Answering without "
                        "document evidence.",
            ))
        else:
            try:
                if version == "v3" and self.crag is not None:
                    crag_result = self.crag.run(
                        question, llm=self.llm, initial_chunks=None
                    )
                    chunks = crag_result.chunks
                    crag_actions = crag_actions + crag_result.actions
                    queries.append(crag_result.final_query)
                    for action in crag_result.actions:
                        trace.append(TraceStep(node="retrieval (CRAG)",
                                               message=action))
                else:
                    outcome = retrieve_for_question(
                        question, self.retriever, self.llm, self.settings,
                        retry_hint=retry_hint,
                    )
                    chunks = outcome.chunks
                    queries.append(outcome.query_used)
                    how = ("verifier's refined query" if retry_hint else
                           ("rewritten query: " if outcome.rewritten else "raw question: "))
                    trace.append(TraceStep(
                        node="retrieval",
                        message=f"Retrieved {len(chunks)} chunks using {how}"
                                f"'{outcome.query_used[:80]}'",
                        detail={"top_score": chunks[0].score if chunks else None},
                    ))
            except VectorStoreEmptyError as exc:
                errors.append(f"retrieval: {exc}")
                trace.append(TraceStep(node="retrieval", message=str(exc)))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"retrieval failed: {exc}")
                logger.exception("Retrieval failed")
                trace.append(TraceStep(node="retrieval",
                                       message=f"Retrieval error: {exc}"))

        updates: Dict[str, Any] = {
            "chunks": chunks,
            "trace": trace,
            "errors": errors,
            "queries_used": queries,
            "crag_actions": crag_actions,
        }
        if verification is not None:
            # we re-entered retrieval after a failed verification: this is
            # one of the (at most 2) verifier retries
            updates["retry_count"] = retry_count + 1
        return updates

    def node_tool(self, state: AppState) -> Dict[str, Any]:
        question = state["question"]
        routing = state.get("routing") or RoutingDecision()
        try:
            results = run_tools(question, routing, self.settings, self.llm)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Tool execution failed")
            from src.schemas import ToolResult

            results = [ToolResult(
                tool_name="tool_agent", status="error",
                human_readable=f"The calculator failed: {exc}",
            )]
        trace = list(state.get("trace", []))
        for tr in results:
            trace.append(TraceStep(
                node="tool",
                message=f"{tr.tool_name} [{tr.status}]: {tr.human_readable[:140]}",
                detail=tr.arguments,
            ))
        if not results:
            trace.append(TraceStep(node="tool", message="No tool call needed."))
        return {"tool_results": results, "trace": trace}

    def node_answer(self, state: AppState) -> Dict[str, Any]:
        question = state["question"]
        chunks = state.get("chunks", [])
        tool_results = state.get("tool_results", [])
        routing = state.get("routing") or RoutingDecision()
        retry_count = state.get("retry_count", 0)
        attempt_note = ""
        verification = state.get("verification")
        if retry_count > 0 and verification is not None:
            attempt_note = (
                "A previous answer attempt had problems: "
                + "; ".join(verification.issues[:3])
                + ". Search again and write a better, fully cited answer."
            )
        if not routing.needs_documents and not routing.needs_tool:
            answer, extractive = (
                "I am the Pakistan Citizen Services Assistant. I can answer "
                "questions about Pakistani passports, NADRA CNIC cards, "
                "Punjab driving licences and FBR tax registration. Please "
                "ask me about one of those services.",
                True,
            )
        else:
            answer, extractive = generate_answer(
                question, chunks, tool_results, self.llm, self.settings,
                attempt_note=attempt_note,
            )
        mode = ("LLM answer" if not extractive else
                "extractive answer (no LLM available)")
        return {
            "answer": answer,
            "extractive_only": extractive,
            "trace": _trace(state, "answer",
                            f"Answer drafted ({mode}, attempt "
                            f"{retry_count + 1})."),
        }

    def node_verify(self, state: AppState) -> Dict[str, Any]:
        question = state["question"]
        answer = state.get("answer", "")
        chunks = state.get("chunks", [])
        tool_results = state.get("tool_results", [])
        try:
            decision = verify_answer(
                question, answer, chunks, tool_results, self.llm, self.settings
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Verifier crashed")
            decision = VerifierDecision(
                supported=True, issues=[f"verifier error: {exc}"],
                checked_by="error-fallback",
            )
        message = (
            "Verification passed: answer is supported by the sources."
            if decision.supported
            else "Verification found problems: " + "; ".join(decision.issues[:2])
        )
        return {
            "verification": decision,
            "trace": _trace(state, "verifier",
                            f"{message} (checked by {decision.checked_by})"),
        }

    def node_finalize(self, state: AppState) -> Dict[str, Any]:
        routing = state.get("routing") or RoutingDecision()
        chunks = state.get("chunks", [])
        answer = state.get("answer", "")
        verification = state.get("verification")
        retry_count = state.get("retry_count", 0)
        errors = list(state.get("errors", []))
        trace = list(state.get("trace", []))

        if (
            not verification or not verification.supported
        ) and not looks_like_refusal(answer) and retry_count > 0:
            warning = (
                "Warning: after the maximum number of verification retries, "
                "the answer could still not be fully confirmed against the "
                "sources. Please verify on the official website."
            )
            answer = answer + "\n\n" + warning
            trace.append(TraceStep(node="finalize", message=warning))

        final = FinalResult(
            question=state["question"],
            answer=answer,
            version=state.get("version", "v2"),
            routing=routing,
            sources=build_source_list(chunks),
            tool_results=state.get("tool_results", []),
            trace=trace,
            retries_used=retry_count,
            verification_supported=(
                verification.supported if verification else None
            ),
            refusal=(
                routing.out_of_scope or looks_like_refusal(answer)
            ),
            extractive_only=state.get("extractive_only", False),
            queries_used=state.get("queries_used", []),
            crag_actions=state.get("crag_actions", []),
            errors=errors,
            meta={"crag_enabled": state.get("version", "v2") == "v3"},
        )
        return {"final": final}

    # ------------------------------------------------- conditional edges
    def _after_router(self, state: AppState) -> str:
        routing = state.get("routing")
        if routing is None or routing.out_of_scope:
            return "decline"
        if routing.needs_documents:
            return "retrieval"
        if routing.needs_tool:
            return "tool"
        return "answer"

    def _after_retrieval(self, state: AppState) -> str:
        routing = state.get("routing")
        if routing is not None and routing.needs_tool:
            return "tool"
        return "answer"

    def _after_verify(self, state: AppState) -> str:
        verification = state.get("verification")
        retry_count = state.get("retry_count", 0)
        if verification is not None and verification.supported:
            return "finalize"
        if (
            verification is not None
            and verification.retry_hint
            and retry_count < self.settings.agents.max_verify_retries
        ):
            return "retrieval"
        return "finalize"

    # ------------------------------------------------------- build / run
    def build(self, version: str = "v2"):
        """Compile (and cache) the LangGraph for a version."""
        if version in self._compiled:
            return self._compiled[version]

        graph = StateGraph(AppState)
        graph.add_node("router", self.node_router)
        graph.add_node("decline", self.node_decline)
        graph.add_node("retrieval", self.node_retrieval)
        graph.add_node("tool", self.node_tool)
        graph.add_node("answer", self.node_answer)
        graph.add_node("verifier", self.node_verify)
        graph.add_node("finalize", self.node_finalize)

        graph.add_edge(START, "router")
        graph.add_conditional_edges(
            "router", self._after_router,
            {"decline": "decline", "retrieval": "retrieval",
             "tool": "tool", "answer": "answer"},
        )
        graph.add_edge("decline", END)
        graph.add_conditional_edges(
            "retrieval", self._after_retrieval,
            {"tool": "tool", "answer": "answer"},
        )
        graph.add_edge("tool", "answer")
        graph.add_edge("answer", "verifier")
        graph.add_conditional_edges(
            "verifier", self._after_verify,
            {"retrieval": "retrieval", "finalize": "finalize"},
        )
        graph.add_edge("finalize", END)

        compiled = graph.compile()
        self._compiled[version] = compiled
        return compiled

    def ask(self, question: str, version: str = "v2") -> FinalResult:
        """Run the full workflow for one question. Never raises."""
        app = self.build(version)
        initial: AppState = {"question": question, "version": version}
        try:
            state = app.invoke(
                initial,
                config={"recursion_limit": 50},
            )
            final = state.get("final")
            if final is None:  # defensive: graph ended without finalize
                raise RuntimeError("workflow ended without a final result")
            return final
        except Exception as exc:  # noqa: BLE001 - last-resort safety net
            logger.exception("Workflow crashed for question: %s", question)
            return FinalResult(
                question=question,
                answer=(
                    "Sorry - the system hit an unexpected internal error "
                    f"while answering. Please try again. ({exc})"
                ),
                version=version,
                errors=[f"workflow: {exc}"],
            )
