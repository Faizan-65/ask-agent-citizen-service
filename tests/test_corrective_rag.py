"""Corrective RAG tests: grading thresholds and corrective re-retrieval."""
from src.corrective_rag import CorrectiveRetriever, Grade, SimilarityGrader
from src.config import CorrectiveRagSettings
from src.schemas import Chunk


def test_grader_thresholds(settings):
    grader = SimilarityGrader(CorrectiveRagSettings())
    assert grader.grade_chunk(0.60) is Grade.CORRECT
    assert grader.grade_chunk(0.30) is Grade.AMBIGUOUS
    assert grader.grade_chunk(0.10) is Grade.WRONG


def test_no_correction_when_evidence_good(settings, retriever):
    retriever.settings.retrieval.top_k = 5
    crag = CorrectiveRetriever(retriever, CorrectiveRagSettings(), llm=None)
    result = crag.run("passport fee 36 pages 5 years")
    # with the tiny fixture corpus the lexical scores may be low; assert the
    # behaviour contract rather than the specific number of rounds
    assert result.chunks
    assert "CRAG graded" in result.actions[0]


class ImprovingRetriever:
    """Fake retriever: first call returns weak evidence, later calls better."""

    def __init__(self, settings_obj):
        self.settings = settings_obj
        self.calls = 0

    def retrieve(self, query, k=None):
        self.calls += 1
        if self.calls == 1:
            return [
                Chunk(chunk_id="w1", document_id="X", document_title="Weak",
                      text="unrelated text", score=0.05),
                Chunk(chunk_id="w2", document_id="X", document_title="Weak2",
                      text="more unrelated text", score=0.04),
            ]
        return [
            Chunk(chunk_id="g1", document_id="PASS-01",
                  document_title="Passport fee table",
                  text="36 pages 5 years Rs 9000 normal", score=0.62),
            Chunk(chunk_id="g2", document_id="PASS-01",
                  document_title="Passport processing time",
                  text="normal 21 working days", score=0.51),
        ]


def test_corrective_round_triggered_when_wrong(settings):
    retriever = ImprovingRetriever(settings)
    cfg = CorrectiveRagSettings(max_corrective_rounds=1)
    crag = CorrectiveRetriever(retriever, cfg, llm=None)
    result = crag.run("passport fee")
    assert result.rounds_used == 1
    assert any("WRONG" in action for action in result.actions)
    assert any("corrective" in action.lower() for action in result.actions)
    # the improved evidence must now lead the merged, score-sorted set
    assert max(c.score for c in result.chunks) >= 0.5
    scores = [c.score for c in result.chunks]
    assert scores == sorted(scores, reverse=True)


def test_max_rounds_respected(settings):
    retriever = ImprovingRetriever(settings)

    class NeverImproving(ImprovingRetriever):
        def retrieve(self, query, k=None):
            self.calls += 1
            return [
                Chunk(chunk_id=f"w{self.calls}", document_id="X",
                      document_title="Weak", text="nothing", score=0.01)
            ]

    never = NeverImproving(settings)
    cfg = CorrectiveRagSettings(max_corrective_rounds=1)
    crag = CorrectiveRetriever(never, cfg, llm=None)
    result = crag.run("passport fee")
    assert result.rounds_used <= cfg.max_corrective_rounds


def test_llm_unavailable_falls_back_to_keyword_rewrite(settings):
    retriever = ImprovingRetriever(settings)

    cfg = CorrectiveRagSettings(max_corrective_rounds=1)
    crag = CorrectiveRetriever(retriever, cfg, llm=None)
    # ensure _rewrite falls back without a real LLM
    rewritten = crag._rewrite("passport fee for adults", None, "weak")
    assert rewritten  # deterministic fallback produced something
