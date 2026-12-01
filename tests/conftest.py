"""Shared pytest fixtures.

Tests are fully offline and deterministic:
  * the embedding backend is 'hashing' (no model download)
  * the LLM is a FakeLLM with scripted answers (no API calls)
"""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings  # noqa: E402
from src.embeddings import HashingEmbedder  # noqa: E402
from src.retrieval import Retriever  # noqa: E402
from src.schemas import Chunk  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402


class FakeLLM:
    """Scripted LLM used by agent/graph/evaluation tests (no API calls)."""

    provider_name = "fake"
    model_name = "fake-llm"

    def __init__(self, route_json=None, rewrite_query="official passport fee requirements",
                 answer_text="The official fee is Rs 9,000 for a 36-page 5-year "
                             "passport with normal processing [1].",
                 verify_sequence=None, judge_score=5):
        self.route_json = route_json
        self.rewrite_query = rewrite_query
        self.answer_text = answer_text
        self.verify_sequence = verify_sequence or [
            {"supported": True, "issues": [], "retry_hint": None}
        ]
        self._verify_calls = 0
        self.judge_score = judge_score
        self.calls: list = []

    def generate(self, prompt, system=None, temperature=None,
                 max_output_tokens=None, use_cache=True):
        self.calls.append(prompt[:80])
        if "Routing JSON:" in prompt:
            import json

            return json.dumps(self.route_json or {
                "needs_documents": True, "needs_tool": False,
                "tool_name": None, "out_of_scope": False,
                "service": "passport", "reason": "test",
            })
        if "Rewrite the following citizen question" in prompt or \
           "Rewrite this question" in prompt:
            return self.rewrite_query
        if "Draft answer to verify:" in prompt:
            verdict = self.verify_sequence[
                min(self._verify_calls, len(self.verify_sequence) - 1)
            ]
            self._verify_calls += 1
            import json

            return json.dumps(verdict)
        if "Write the final cited answer now." in prompt:
            return self.answer_text
        if "Correctness JSON:" in prompt:
            import json

            return json.dumps({"score": self.judge_score,
                               "justification": "matches reference"})
        if "Faithfulness JSON:" in prompt:
            import json

            return json.dumps({"score": self.judge_score,
                               "justification": "grounded in sources"})
        if "retrieval relevance grader" in prompt:
            import json

            return json.dumps({"relevant": True, "reason": "test"})
        return "OK"


@pytest.fixture()
def settings():
    return Settings()


@pytest.fixture()
def embedder(settings):
    return HashingEmbedder(settings.embedding)


@pytest.fixture()
def sample_chunks():
    return [
        Chunk(
            chunk_id="PASS-01::c001::aaaaaaaa",
            document_id="PASS-01",
            document_title="Ordinary Passport - Requirements and Fee Table",
            source_url="https://dgip.gov.pk/passport/ordinary-passport.php",
            source_name="DGI&P",
            category="passport",
            page_number=1,
            text="Ordinary passport fee table: 36 pages 5 years normal Rs.9,000 "
                 "urgent Rs.15,000; 10 years normal Rs.13,500 urgent Rs.22,500.",
            token_count=30,
            chunk_index=0,
            content_hash="aaaaaaaaaaaaaaaa",
        ),
        Chunk(
            chunk_id="PASS-01::c002::bbbbbbbb",
            document_id="PASS-01",
            document_title="Ordinary Passport - Requirements and Fee Table",
            source_url="https://dgip.gov.pk/passport/ordinary-passport.php",
            source_name="DGI&P",
            category="passport",
            page_number=1,
            text="Processing time: normal category 21 working days, urgent "
                 "category 5 working days. Courier delivery time is not included.",
            token_count=28,
            chunk_index=1,
            content_hash="bbbbbbbbbbbbbbbb",
        ),
        Chunk(
            chunk_id="DL-01::c001::cccccccc",
            document_id="DL-01",
            document_title="DLIMS Punjab Fee Structure",
            source_url="https://dlims.punjab.gov.pk/fee_structure",
            source_name="DLIMS Punjab",
            category="driving_licence",
            page_number=1,
            text="Regular licence Car/Jeep: test fee Rs.150, licence fee after "
                 "passing test Rs.1350, courier fee Rs.480, total Rs.1830.",
            token_count=28,
            chunk_index=0,
            content_hash="cccccccccccccccc",
        ),
    ]


@pytest.fixture()
def retriever(embedder, sample_chunks, settings):
    vectors = embedder.embed([c.text for c in sample_chunks])
    store = VectorStore.build(sample_chunks, vectors)
    return Retriever(embedder, store, settings)


@pytest.fixture()
def workflow_factory(settings):
    """Build AskAgentWorkflow instances with injected llm/retriever."""

    def _factory(llm, retriever_instance):
        from src.graph import AskAgentWorkflow

        return AskAgentWorkflow(settings, llm, retriever_instance)

    return _factory


@pytest.fixture()
def fake_llm():
    """Expose the FakeLLM class to tests via fixture injection."""
    return FakeLLM
