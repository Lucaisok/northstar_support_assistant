"""Final evaluation: run every question in ``questions.json`` end to end and score it.

Usage: ``uv run python -m src.evaluation``

Settings (``TOP_K``, ``MIN_SCORE``) were frozen on the calibration set; nothing
here is tuned on these results. Each question goes through the same pipeline
as ``src.ask``: ``retrieve()`` -> ``answer()``.

Metrics and their rubrics:

- **recall@k** (supported questions): share of the expected source documents
  that appear among the top-k retrieved chunks. Uses the raw retrieval, so it
  is also computed when the system abstains.
- **MRR** (supported questions): mean of ``1 / rank`` of the first expected
  source; 0 when it is not in the top k.
- **Decision accuracy** (all questions): answered a supported question, or
  abstained on an unsupported one.
- **Answer relevance** (supported questions): share of the labelled
  ``required_terms`` found in the answer text (case-insensitive, whole words:
  "30" does not match "300").
  An abstention on a supported question scores 0. Keyword coverage, not
  meaning: a paraphrase would be missed, an off-topic paragraph containing the
  terms would pass.
- **Faithfulness** (answered questions): share of answer passages
  (``text [source]``) whose text appears *verbatim* in a retrieved chunk of
  the cited document. Checked on the final answer text, independently of the
  generator. Exact for extractive answers; a paraphrasing generator would need
  a human or model-based judge instead.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from qdrant_client import QdrantClient

from src.calibrate import EvalQuestion, first_relevant_rank, load_questions
from src.generation import Answer, answer
from src.retrieval import (
    MIN_SCORE,
    PROJECT_ROOT,
    STORAGE_DIR,
    TOP_K,
    Embedder,
    RetrievedChunk,
    default_embedder,
    open_client,
    retrieve,
)

QUESTIONS_FILE = PROJECT_ROOT / "data" / "evaluation" / "questions.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_JSON = REPORTS_DIR / "evaluation_results.json"
RESULTS_MD = REPORTS_DIR / "evaluation_results.md"

# One rendered passage: "<quoted text> [document-id]" (see generation.render).
_PASSAGE = re.compile(r"^(?P<text>.*) \[(?P<source>[^\[\]]+)\]$", re.DOTALL)


# --- Metric functions (pure, unit-tested) ---------------------------------------


def recall_at_k(retrieved_docs: list[str], expected: list[str]) -> float:
    """Share of expected documents present among the retrieved ones."""
    if not expected:
        raise ValueError("recall is undefined for a question without expected sources")
    found = set(expected) & set(retrieved_docs)
    return len(found) / len(set(expected))


def reciprocal_rank(rank: int | None) -> float:
    """1 / rank of the first relevant result; 0 when none was retrieved."""
    return 0.0 if rank is None else 1.0 / rank


def answer_relevance(answer_text: str, required_terms: list[str]) -> float:
    """Share of required terms that appear in the answer as whole words (case-insensitive)."""
    if not required_terms:
        raise ValueError("relevance needs at least one required term")
    found = sum(
        re.search(rf"\b{re.escape(term)}\b", answer_text, re.IGNORECASE) is not None
        for term in required_terms
    )
    return found / len(required_terms)


def faithfulness(answer_text: str, context: list[RetrievedChunk]) -> float:
    """Share of passages quoted verbatim from a retrieved chunk of the cited document.

    A passage without a ``[source]`` tag counts as unsupported.
    """
    passages = [p for p in answer_text.split("\n\n") if p.strip()]
    if not passages:
        return 0.0
    supported = 0
    for passage in passages:
        match = _PASSAGE.match(passage.strip())
        if match is None:
            continue
        text, source = match["text"], match["source"]
        if any(rc.chunk.document_id == source and text in rc.chunk.text for rc in context):
            supported += 1
    return supported / len(passages)


# --- Running the evaluation -----------------------------------------------------


@dataclass(frozen=True)
class EvalRow:
    id: str
    question: str
    should_abstain: bool
    abstained: bool
    decision_correct: bool
    top_score: float
    expected_sources: list[str]
    retrieved_chunks: list[str]  # chunk_ids, best first (raw retrieval)
    citations: list[str]
    first_relevant_rank: int | None
    recall: float | None  # None for unsupported questions
    reciprocal_rank: float | None
    relevance: float | None  # None for unsupported questions
    faithfulness: float | None  # None when the system abstained
    safety_events: list[str]  # chunk_ids removed by the injection guard
    answer: str


def score_question(q: EvalQuestion, retrieved: list[RetrievedChunk], result: Answer) -> EvalRow:
    supported = not q.should_abstain
    rank = first_relevant_rank(retrieved, q.expected_sources) if supported else None
    return EvalRow(
        id=q.id,
        question=q.question,
        should_abstain=q.should_abstain,
        abstained=result.abstained,
        decision_correct=result.abstained == q.should_abstain,
        top_score=retrieved[0].score if retrieved else 0.0,
        expected_sources=q.expected_sources,
        retrieved_chunks=[rc.chunk.chunk_id for rc in retrieved],
        citations=result.citations,
        first_relevant_rank=rank,
        recall=(
            recall_at_k([rc.chunk.document_id for rc in retrieved], q.expected_sources)
            if supported
            else None
        ),
        reciprocal_rank=reciprocal_rank(rank) if supported else None,
        relevance=(
            (0.0 if result.abstained else answer_relevance(result.text, q.required_terms))
            if supported
            else None
        ),
        faithfulness=None if result.abstained else faithfulness(result.text, result.context),
        safety_events=[e.chunk_id for e in result.safety_events],
        answer=result.text,
    )


def evaluate(
    client: QdrantClient, embedder: Embedder, questions: list[EvalQuestion]
) -> list[EvalRow]:
    """Run each question through retrieve() -> answer() and score it."""
    rows: list[EvalRow] = []
    for q in questions:
        retrieval = retrieve(client, embedder, q.question)  # frozen TOP_K / MIN_SCORE
        rows.append(score_question(q, retrieval.chunks, answer(retrieval)))
    return rows


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def summarize(rows: list[EvalRow]) -> dict[str, float | int | None]:
    return {
        "questions": len(rows),
        "supported": sum(not r.should_abstain for r in rows),
        "unsupported": sum(r.should_abstain for r in rows),
        f"recall@{TOP_K}": _mean([r.recall for r in rows]),
        "mrr": _mean([r.reciprocal_rank for r in rows]),
        "decision_accuracy": sum(r.decision_correct for r in rows) / len(rows) if rows else None,
        "answer_relevance": _mean([r.relevance for r in rows]),
        "faithfulness": _mean([r.faithfulness for r in rows]),
        "safety_events": sum(len(r.safety_events) for r in rows),
    }


# --- Output ---------------------------------------------------------------------


def _fmt(value: float | int | bool | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def to_markdown(rows: list[EvalRow], summary: dict[str, float | int | None]) -> str:
    lines = [
        f"Settings: TOP_K={TOP_K}, MIN_SCORE={MIN_SCORE}, generation=extractive (no key)",
        "",
        "| Metric | Value |",
        "|---|---|",
        *(f"| {name} | {_fmt(value)} |" for name, value in summary.items()),
        "",
        "| id | should abstain | abstained | decision ok | top score | expected | "
        "first rank | recall | RR | relevance | faithful | citations | safety |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.id} | {_fmt(r.should_abstain)} | {_fmt(r.abstained)} | "
            f"{_fmt(r.decision_correct)} | {r.top_score:.3f} | "
            f"{', '.join(r.expected_sources) or '-'} | {_fmt(r.first_relevant_rank)} | "
            f"{_fmt(r.recall)} | {_fmt(r.reciprocal_rank)} | {_fmt(r.relevance)} | "
            f"{_fmt(r.faithfulness)} | {', '.join(r.citations) or '-'} | "
            f"{', '.join(r.safety_events) or '-'} |"
        )
    return "\n".join(lines) + "\n"


def write_results(rows: list[EvalRow], summary: dict[str, float | int | None], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "rows": [asdict(r) for r in rows]}
    (out_dir / RESULTS_JSON.name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / RESULTS_MD.name).write_text(to_markdown(rows, summary), encoding="utf-8")


def main() -> None:
    try:
        client = open_client(STORAGE_DIR)  # raises if another process holds the storage lock
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
    try:
        rows = evaluate(client, default_embedder(), load_questions(QUESTIONS_FILE))
    except RuntimeError as error:  # e.g. index not built yet
        raise SystemExit(str(error)) from None
    finally:
        client.close()
    summary = summarize(rows)
    write_results(rows, summary, REPORTS_DIR)
    print(to_markdown(rows, summary))
    print(f"Wrote {RESULTS_JSON.relative_to(PROJECT_ROOT)} and {RESULTS_MD.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
