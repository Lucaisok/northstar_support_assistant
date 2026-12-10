"""Vector index and top-k search."""

from __future__ import annotations

import pytest
from qdrant_client import QdrantClient

from src.ingestion import Chunk
from src.retrieval import COLLECTION, Embedder, build_index, search
from tests.conftest import HashEmbedder


class FailingEmbedder:
    backend = "fails"

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("model download failed")


def test_index_has_one_point_per_chunk(indexed_client: QdrantClient, chunks: list[Chunk]) -> None:
    assert indexed_client.count(COLLECTION).count == len(chunks)


def test_search_returns_chunks_with_metadata_best_first(
    indexed_client: QdrantClient, hash_embedder: HashEmbedder, chunks: list[Chunk]
) -> None:
    target = next(c for c in chunks if c.chunk_id == "billing-refunds#0")
    results = search(indexed_client, hash_embedder, target.embedding_text, top_k=3)
    assert [r.rank for r in results] == [1, 2, 3]
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)
    assert all(r.chunk in chunks for r in results)  # payload round-trips to a Chunk
    assert results[0].chunk == target  # identical text -> best match
    assert results[0].score == pytest.approx(1.0, abs=1e-3)


def test_rebuild_replaces_instead_of_duplicating(
    indexed_client: QdrantClient, hash_embedder: HashEmbedder, chunks: list[Chunk]
) -> None:
    build_index(indexed_client, chunks, hash_embedder)
    assert indexed_client.count(COLLECTION).count == len(chunks)


def test_failed_rebuild_keeps_previous_index(
    indexed_client: QdrantClient, chunks: list[Chunk]
) -> None:
    with pytest.raises(RuntimeError):
        build_index(indexed_client, chunks, FailingEmbedder())
    assert indexed_client.count(COLLECTION).count == len(chunks)


def test_empty_chunk_list_does_not_wipe_index(
    indexed_client: QdrantClient, hash_embedder: HashEmbedder, chunks: list[Chunk]
) -> None:
    with pytest.raises(ValueError):
        build_index(indexed_client, [], hash_embedder)
    assert indexed_client.count(COLLECTION).count == len(chunks)


def test_search_without_index_explains_how_to_build(
    memory_client: QdrantClient, hash_embedder: HashEmbedder
) -> None:
    with pytest.raises(RuntimeError, match="src.build_index"):
        search(memory_client, hash_embedder, "anything", top_k=3)


def test_search_rejects_non_positive_top_k(
    indexed_client: QdrantClient, hash_embedder: HashEmbedder
) -> None:
    with pytest.raises(ValueError):
        search(indexed_client, hash_embedder, "anything", top_k=0)


# --- Integration: real MiniLM embeddings ------------------------------------


@pytest.mark.parametrize(
    ("question", "expected_doc"),
    [
        ("I was charged twice for the same invoice. What must I send and when?", "billing-refunds"),
        ("I lost my phone and cannot log in with two-factor authentication.", "account-mfa"),
        ("How often are status page updates posted during an outage?", "technical-incidents"),
    ],
)
def test_real_model_retrieves_expected_document_in_top_3(
    memory_client: QdrantClient,
    chunks: list[Chunk],
    real_embedder: Embedder,
    question: str,
    expected_doc: str,
) -> None:
    build_index(memory_client, chunks, real_embedder)
    results = search(memory_client, real_embedder, question, top_k=3)
    assert expected_doc in {r.chunk.document_id for r in results}


def test_real_model_scores_off_topic_question_low(
    memory_client: QdrantClient, chunks: list[Chunk], real_embedder: Embedder
) -> None:
    build_index(memory_client, chunks, real_embedder)
    [best] = search(memory_client, real_embedder, "What is the weather in Berlin today?", top_k=1)
    assert best.score < 0.2
