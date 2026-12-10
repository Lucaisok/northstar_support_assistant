"""Evaluation metrics, per-question scoring, and the end-to-end evaluation loop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from src.calibrate import EvalQuestion
from src.evaluation import (
    answer_relevance,
    evaluate,
    faithfulness,
    recall_at_k,
    reciprocal_rank,
    score_question,
    summarize,
    to_markdown,
    write_results,
)
from src.generation import Passage, answer
from src.ingestion import Chunk
from src.retrieval import RetrievalResult, RetrievedChunk
from tests.conftest import HashEmbedder


def make_chunk(doc: str, text: str, score: float = 0.8, rank: int = 1) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"{doc}#0", document_id=doc, title=doc, section=None, chunk_index=0, text=text
    )
    return RetrievedChunk(chunk=chunk, score=score, rank=rank)


def make_question(
    should_abstain: bool = False,
    expected: list[str] | None = None,
    terms: list[str] | None = None,
) -> EvalQuestion:
    return EvalQuestion(
        id="t01",
        question="How long do refunds take?",
        expected_sources=[] if should_abstain else (expected or ["billing-refunds"]),
        required_terms=[] if should_abstain else (terms or ["30 days"]),
        should_abstain=should_abstain,
    )


def make_retrieval(chunks: list[RetrievedChunk], abstain: bool = False) -> RetrievalResult:
    top = chunks[0].score if chunks else 0.0
    return RetrievalResult(query="q", chunks=chunks, abstain=abstain, top_score=top, min_score=0.47)


REFUND = make_chunk("billing-refunds", "Refunds are issued within 30 days.")
OTHER = make_chunk("account-mfa", "Reset MFA via the registered email.", score=0.6, rank=2)


# --- recall@k / reciprocal rank -------------------------------------------------


def test_recall_counts_share_of_expected_documents() -> None:
    assert recall_at_k(["a", "b", "c"], ["a"]) == 1.0
    assert recall_at_k(["a", "c"], ["a", "b"]) == 0.5
    assert recall_at_k(["c"], ["a", "b"]) == 0.0


def test_recall_ignores_duplicate_chunks_of_same_document() -> None:
    assert recall_at_k(["a", "a", "a"], ["a", "b"]) == 0.5


def test_recall_undefined_without_expected_sources() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["a"], [])


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(1) == 1.0
    assert reciprocal_rank(2) == 0.5
    assert reciprocal_rank(None) == 0.0


# --- answer relevance -----------------------------------------------------------


def test_relevance_is_share_of_terms_case_insensitive() -> None:
    assert answer_relevance("Include the INVOICE NUMBER.", ["invoice number", "30"]) == 0.5


def test_relevance_matches_whole_words_only() -> None:
    # review fix: "30" must not match "300", "reason" must not match "reasonable"
    assert answer_relevance("Refunds above 300 EUR need approval.", ["30"]) == 0.0
    assert answer_relevance("Give a reasonable notice.", ["reason"]) == 0.0
    assert answer_relevance("Refunds within 30 days.", ["30"]) == 1.0


def test_relevance_needs_terms() -> None:
    with pytest.raises(ValueError):
        answer_relevance("anything", [])


# --- faithfulness ---------------------------------------------------------------


def test_extractive_answer_is_fully_faithful() -> None:
    result = answer(make_retrieval([REFUND, OTHER]))
    assert faithfulness(result.text, result.context) == 1.0


def test_fabricated_passage_is_unfaithful() -> None:
    """Review #1: a generator that invents text must score below 1.0."""

    def inventive(question: str, context: list[RetrievedChunk]) -> list[Passage]:
        return [
            Passage(text=context[0].chunk.text, source="billing-refunds"),
            Passage(text="Refunds are always instant.", source="billing-refunds"),
        ]

    result = answer(make_retrieval([REFUND]), generate=inventive)
    assert not result.abstained
    assert faithfulness(result.text, result.context) == 0.5


def test_quote_attributed_to_wrong_document_is_unfaithful() -> None:
    text = f"{REFUND.chunk.text} [account-mfa]"
    assert faithfulness(text, [REFUND, OTHER]) == 0.0


def test_passage_without_citation_is_unfaithful() -> None:
    assert faithfulness(REFUND.chunk.text, [REFUND]) == 0.0
    assert faithfulness("", [REFUND]) == 0.0


# --- per-question scoring -------------------------------------------------------


def test_score_supported_answered_question() -> None:
    retrieval = make_retrieval([OTHER, REFUND])
    row = score_question(make_question(), retrieval.chunks, answer(retrieval))
    assert row.decision_correct and not row.abstained
    assert row.first_relevant_rank == 1  # ranks come from the chunks themselves
    assert row.recall == 1.0
    assert row.relevance == 1.0
    assert row.faithfulness == 1.0


def test_score_supported_but_abstained_question() -> None:
    weak = make_chunk("billing-refunds", "Refunds are issued within 30 days.", score=0.2)
    retrieval = make_retrieval([weak], abstain=True)
    row = score_question(make_question(), retrieval.chunks, answer(retrieval))
    assert row.abstained and not row.decision_correct
    assert row.recall == 1.0  # retrieval still found the right document
    assert row.relevance == 0.0  # an abstention gives no answer
    assert row.faithfulness is None


def test_score_unsupported_question_has_no_retrieval_metrics() -> None:
    retrieval = make_retrieval([OTHER], abstain=True)
    row = score_question(make_question(should_abstain=True), retrieval.chunks, answer(retrieval))
    assert row.decision_correct
    assert row.recall is None and row.reciprocal_rank is None and row.relevance is None


def test_summarize_averages_only_defined_values() -> None:
    supported = make_retrieval([REFUND])
    unsupported = make_retrieval([OTHER], abstain=True)
    rows = [
        score_question(make_question(), supported.chunks, answer(supported)),
        score_question(make_question(should_abstain=True), unsupported.chunks, answer(unsupported)),
    ]
    summary = summarize(rows)
    assert summary["decision_accuracy"] == 1.0
    assert summary["mrr"] == 1.0  # unsupported row (None) not averaged in
    assert summary["faithfulness"] == 1.0


def test_summarize_empty() -> None:
    summary = summarize([])
    assert summary["questions"] == 0
    assert summary["decision_accuracy"] is None and summary["mrr"] is None


# --- end to end (fake embedder) -------------------------------------------------


def test_evaluate_runs_every_question_and_writes_reports(
    indexed_client: QdrantClient, hash_embedder: HashEmbedder, tmp_path: Path
) -> None:
    questions = [
        make_question(terms=["refund"]),
        EvalQuestion(
            id="t02",
            question="zzz qqq xxx",  # no word overlap -> abstain
            expected_sources=[],
            required_terms=[],
            should_abstain=True,
        ),
    ]
    rows = evaluate(indexed_client, hash_embedder, questions)
    assert [r.id for r in rows] == ["t01", "t02"]
    assert rows[1].abstained

    summary = summarize(rows)
    write_results(rows, summary, tmp_path)
    saved = json.loads((tmp_path / "evaluation_results.json").read_text(encoding="utf-8"))
    assert len(saved["rows"]) == 2
    markdown = (tmp_path / "evaluation_results.md").read_text(encoding="utf-8")
    assert markdown == to_markdown(rows, summary)
    assert "| t01 |" in markdown and "| t02 |" in markdown
