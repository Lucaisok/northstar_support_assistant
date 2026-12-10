"""Calibration helpers: question loading, rank lookup, decision accuracy."""

from __future__ import annotations

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

import src.calibrate as calibrate_module
from src.calibrate import (
    CALIBRATION_FILE,
    CalibrationRow,
    EvalQuestion,
    calibrate,
    decision_accuracy,
    first_relevant_rank,
    load_questions,
)
from src.ingestion import Chunk
from src.retrieval import COLLECTION, EMBEDDING_DIM, RetrievedChunk
from tests.conftest import HashEmbedder


def _question(should_abstain: bool) -> EvalQuestion:
    return EvalQuestion(
        id="x", question="q", expected_sources=[], required_terms=[], should_abstain=should_abstain
    )


def _row(score: float, should_abstain: bool) -> CalibrationRow:
    return CalibrationRow(
        question=_question(should_abstain), top_score=score, top_chunk_id="d#0", expected_rank=None
    )


def _hit(document_id: str, rank: int) -> RetrievedChunk:
    chunk = Chunk(f"{document_id}#0", document_id, "T", None, 0, "text")
    return RetrievedChunk(chunk=chunk, score=1.0 - rank / 10, rank=rank)


def test_load_questions_reads_calibration_set() -> None:
    questions = load_questions(CALIBRATION_FILE)
    assert len(questions) == 6
    assert sum(q.should_abstain for q in questions) == 3
    assert all(q.expected_sources == [] for q in questions if q.should_abstain)


def test_first_relevant_rank() -> None:
    results = [_hit("invoice-corrections", 1), _hit("billing-refunds", 2)]
    assert first_relevant_rank(results, ["billing-refunds"]) == 2
    assert first_relevant_rank(results, ["account-mfa"]) is None
    assert first_relevant_rank(results, []) is None  # unsupported question


def test_decision_accuracy_counts_answers_and_abstentions() -> None:
    rows = [_row(0.7, False), _row(0.5, False), _row(0.44, True), _row(0.3, True)]
    assert decision_accuracy(rows, 0.47) == 1.0
    assert decision_accuracy(rows, 0.6) == 0.75  # 0.5 supported question now abstains
    assert decision_accuracy(rows, 0.4) == 0.75  # 0.44 unsupported question now answered
    assert decision_accuracy(rows, 0.5) == 1.0  # score == threshold -> answer


def test_calibrate_on_empty_index_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch, memory_client: QdrantClient, hash_embedder: HashEmbedder
) -> None:
    memory_client.create_collection(
        COLLECTION, vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)
    )
    monkeypatch.setattr(calibrate_module, "open_client", lambda _path: memory_client)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(calibrate_module, "default_embedder", lambda: hash_embedder)
    with pytest.raises(RuntimeError, match="empty"):
        calibrate([_question(False)])
