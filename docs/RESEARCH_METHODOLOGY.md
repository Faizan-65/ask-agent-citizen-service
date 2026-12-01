# Research Methodology

## Research problem

Can a small agentic RAG system give **verifiable, source-cited answers**
about Pakistani public services — and does **Corrective RAG** (grading
retrieved evidence before answering) measurably improve answer quality on
an official-documents corpus?

## Research questions

* **RQ1:** How much does full Agentic RAG (V2) improve correctness,
  faithfulness, tool accuracy and refusal behaviour over a plain LLM (V1)?
* **RQ2:** Does the CRAG extension (V3) further improve retrieval and
  answer quality compared with V2?
* **RQ3:** Where does the system still fail, and why?

## Baseline and proposed approach

* **Baseline (V1):** the same LLM answering directly (no corpus, no tools)
  — the status quo a citizen would face with a generic chatbot.
* **Proposed (V2):** RAG over collected official documents + four agents
  (router / retrieval / tool / answer-verifier) + deterministic
  calculators + at-most-2 verification retries.
* **Extension (V3):** CRAG-style retrieval grading with corrective
  re-querying (Yan et al., 2024, arXiv:2401.15884) — implemented as a
  documented simplification (see `CORRECTIVE_RAG_IMPLEMENTATION.md`).

## Experimental design

* 30-question test set (18 document / 8 tool / 4 unanswerable) with
  reference answers and expected sources (`data/test_questions.json`).
* Three configurations, one judge, one run directory per experiment
  (resume-safe). Same temperature for answering; judge at temperature 0.
* Metrics: Recall@5, tool accuracy, refusal accuracy, judge correctness
  and faithfulness (1–5), judge validated by humans on 10 questions.
* Failure analysis: three lowest-scoring cases examined with their trace,
  retrieval scores, CRAG actions and judge justifications.

## Evaluation metrics

Defined precisely in `EVALUATION_METHODOLOGY.md` (formulas, marker lists,
N/A handling for the baseline).

## Threats to validity

1. **Construct:** judge scores approximate but do not equal human
   judgement → mitigated by the mandatory manual check on 10 questions.
2. **Internal:** V2/V3 share every component except CRAG; the cache could
   mask provider variability (acceptable: determinism is desired).
3. **External:** one domain, one corpus, one language; results may not
   transfer — stated in the report.
4. **Statistical:** 30 questions → report means plus per-question detail;
   do not claim significance tests the sample cannot support.
5. **Data:** reference answers authored by the developers (mitigate by
   keeping them short, factual, and tied to official documents).

## Limitations

* Corpus completeness depends on student collection (validator enforces ≥30).
* Similarity-threshold grading is not the paper's trained evaluator.
* Fee tables age; entries carry source URL + effective date + verification
  status, and `unavailable` is the designed answer for unverified data.
* English-language pages only; Urdu content is out of scope.

## Academic integrity commitments

No invented results or citations; every experiment number in the report
must come from a `results.jsonl` record you can show; simplifications
stated where they exist; raw outputs preserved under
`evaluation/results/`.
