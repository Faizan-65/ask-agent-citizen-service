"""Pydantic data models shared by every agent and evaluation module.

These models are the "contracts" between the four agents. Because every
agent reads and writes these typed objects, invalid data is caught early
with a clear error message instead of crashing deep inside the workflow.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------
# RAG pipeline models
# ---------------------------------------------------------------
class Chunk(BaseModel):
    """One searchable piece of a document, with full citation metadata."""

    chunk_id: str
    document_id: str
    document_title: str
    source_url: str = ""
    source_name: str = ""
    category: str = ""
    page_number: Optional[int] = None
    section: Optional[str] = None
    collection_date: Optional[str] = None
    text: str
    token_count: int = 0
    chunk_index: int = 0
    content_hash: str = ""
    score: Optional[float] = None  # cosine similarity after retrieval


class RetrievedChunk(Chunk):
    """Alias model kept for readability when chunks come from search."""


# ---------------------------------------------------------------
# Agent models
# ---------------------------------------------------------------
class RoutingDecision(BaseModel):
    """Output of the Router Agent (structured, validated)."""

    needs_documents: bool = False
    needs_tool: bool = False
    tool_name: Optional[Literal["fee_calculator", "processing_date_calculator"]] = None
    out_of_scope: bool = False
    service: Optional[str] = None  # passport | cnic | driving_licence | fbr | None
    reason: str = ""
    decided_by: str = "llm"  # llm | keyword (fallback)


class ToolResult(BaseModel):
    """Output of a deterministic tool call."""

    tool_name: str
    status: Literal["ok", "unavailable", "error", "skipped"] = "skipped"
    arguments: Dict[str, Any] = Field(default_factory=dict)
    result: Optional[Dict[str, Any]] = None
    human_readable: str = ""
    notes: List[str] = Field(default_factory=list)
    source_refs: List[str] = Field(default_factory=list)


class VerifierDecision(BaseModel):
    """Output of the verification step of the Answer + Verifier Agent."""

    supported: bool = False
    issues: List[str] = Field(default_factory=list)
    retry_hint: Optional[str] = None
    checked_by: str = "llm"  # llm | heuristic


class TraceStep(BaseModel):
    """One line of the agent activity log shown in the UI and reports."""

    node: str
    message: str
    detail: Dict[str, Any] = Field(default_factory=dict)


class FinalResult(BaseModel):
    """Everything the workflow returns to the caller (UI or evaluation)."""

    question: str
    answer: str
    version: str  # v1 | v2 | v3
    routing: Optional[RoutingDecision] = None
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    tool_results: List[ToolResult] = Field(default_factory=list)
    trace: List[TraceStep] = Field(default_factory=list)
    retries_used: int = 0
    verification_supported: Optional[bool] = None
    refusal: bool = False
    extractive_only: bool = False  # True when no LLM answered (offline mode)
    queries_used: List[str] = Field(default_factory=list)
    crag_actions: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    meta: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------
# Evaluation models
# ---------------------------------------------------------------
class TestQuestion(BaseModel):
    """One row of data/test_questions.json (30 questions, assignment Part A)."""

    model_config = {"__test__": False}  # not a pytest test class

    id: str
    question: str
    category: str = "general"  # passport | nadra | driving_licence | fbr | general
    answerability: Literal[
        "answerable_from_documents", "requires_tool", "unanswerable"
    ]
    expected_answer: str = ""
    expected_source_doc_ids: List[str] = Field(default_factory=list)
    expected_source_keywords: List[str] = Field(default_factory=list)
    expected_tool: Optional[str] = None
    expected_tool_args: Dict[str, Any] = Field(default_factory=dict)
    expected_tool_output: Dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class JudgeScore(BaseModel):
    """One LLM-judge evaluation of an answer."""

    metric: Literal["correctness", "faithfulness"]
    score: int  # 1..5
    justification: str = ""
    judge_model: str = ""
    raw_response: str = ""
    parse_error: bool = False
