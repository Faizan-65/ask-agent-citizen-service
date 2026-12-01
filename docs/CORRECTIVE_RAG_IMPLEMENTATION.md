# Corrective RAG — Implementation Notes (Part C paper extension)

**Paper:** Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, Zhen-Hua Ling.
*Corrective Retrieval Augmented Generation.* arXiv:2401.15884 (2024).
<https://arxiv.org/abs/2401.15884>

**Assignment wording (p.3):** *"Corrective RAG (Yan et al., 2024) — Grade
retrieved chunks; re-query when they are poor."* This is exactly the scope
we implement, and we say precisely where we are simpler than the paper.

---

## 1. The original idea (short, accurate summary)

CRAG sits **between the retriever and the generator**. An evaluator scores
each retrieved document; on the basis of those scores CRAG either keeps the
evidence (**Correct**), refines and re-retrieves (**Incorrect**), or falls
back to web search when the corpus cannot answer. It also decomposes and
recomposes retrieved documents to keep only the useful strips. The paper
reports consistent gains across short- and long-form generation datasets
and stresses that CRAG is plug-and-play around existing RAG stacks.

## 2. What we implement (mapping to the paper)

| Paper component | Our implementation | File |
|---|---|---|
| Retrieval evaluator grading documents Correct/Incorrect | `SimilarityGrader`: cosine score of each retrieved chunk vs thresholds `correct=0.45`, `wrong=0.25` → CORRECT / AMBIGUOUS / WRONG; optional LLM grader (`use_llm_grader: true`) | `src/corrective_rag.py` |
| Re-query on incorrect evidence | query rewriting (LLM; deterministic keyword fallback) + one corrective retrieval round (`max_corrective_rounds: 1`) | same |
| Refinement ("decompose-recompose") | AMBIGUOUS case: refine the query with content keywords from the best chunk | same |
| Merge knowledge | corrected + original chunks merged, deduplicated, re-ranked by score, capped at top-k | same |
| Plug-and-play placement | CRAG runs inside the retrieval step of the LangGraph workflow; V2 = without, V3 = with | `src/graph.py` |

## 3. What we deliberately do NOT implement (honest simplifications)

1. **The paper's trained T5 evaluator.** Ours is a lightweight similarity
   grader (or an LLM yes/no grader). We never claim parity with the
   fine-tuned evaluator; thresholds are heuristics tuned on our corpus.
2. **Decompose-recompose strip filtering.** We keep whole chunks.
3. **Web-search fallback** for corpus-unanswerable questions (paid/complex;
   our assignment scope is a fixed official corpus, and honest refusal is
   the required behaviour for missing information).
4. **Multi-round correction** — one corrective round keeps quota usage and
   latency predictable.

These exclusions are also visible in code (constants/flags), in the trace
actions shown to the user, and in the experiment records.

## 4. Why this distinction matters (two verifiers, two jobs)

* **CRAG (V3)** evaluates **retrieval quality**: "is the evidence good
  enough to answer from?"
* **The Answer + Verifier Agent (V2 and V3)** evaluates the **answer**:
  "is every claim supported by the cited sources?"
Both exist in V3, in this order, with different failure actions (re-query
vs. rewrite-answer/retry). This separation follows the master prompt §9.

## 5. How to see it working

* Streamlit: ask with **V3** selected → expand *"Corrective RAG actions
  (V3)"*. Typical line:
  `CRAG graded 5 chunks (1 correct, 2 ambiguous, 2 wrong; best similarity
  0.38) → CRAG evidence graded WRONG ... query rewritten and corrective
  retrieval performed.`
* Test: `pytest tests/test_corrective_rag.py -q` (thresholds, corrective
  round, cap, rewrite fallback).
* Config: `config/settings.yaml → corrective_rag` (thresholds, rounds,
  grader type).

## 6. Experimental contribution (what the report should show)

V2 vs V3 on the same 30 questions, same judge, same retrieval corpus:

| Metric | Expectation |
|---|---|
| Recall@5 | V3 ≥ V2 (re-querying can only add candidates) |
| Correctness | V3 may improve when V2's evidence was weak; watch whether the rewrite actually finds better chunks |
| Faithfulness | similar or better (better evidence → fewer unsupported claims) |
| Latency / API calls | V3 slightly higher (one extra grading + rewrite step; grader is local when `use_llm_grader: false`) |

Report honestly: if V3 ≈ V2 on this corpus, that is a finding — say so and
analyse why (e.g., initial retrieval already strong, or rewrites not
helping with lexical overlap). The failure-case extraction
(`reports/failure_cases.md`) shows the CRAG action lines for every low
score, which is exactly the evidence needed for that analysis.

## 7. Reference list entry (copy into the report)

> Yan, S.-Q., Gu, J.-C., Zhu, Y., & Ling, Z.-H. (2024). Corrective
> Retrieval Augmented Generation. arXiv preprint arXiv:2401.15884.
> <https://arxiv.org/abs/2401.15884>
