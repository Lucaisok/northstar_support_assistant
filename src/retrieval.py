"""Embeddings, the Qdrant vector index, and top-k search.

* Embedding model: ``sentence-transformers/all-MiniLM-L6-v2`` (384 dimensions).
  - On most machines it runs through ``sentence-transformers`` (PyTorch) with a
    pinned Hugging Face revision.
  - PyTorch has no Intel-Mac wheels, so there the same model runs through
    ``fastembed`` (ONNX export ``Qdrant/all-MiniLM-L6-v2-onnx``).
  Both produce L2-normalised vectors, so cosine similarity = dot product.
* Vector store: Qdrant in *local mode* - a real vector database that runs
  inside the Python process and persists to a folder; no server or Docker.
  Distance = cosine; one point per chunk; the chunk metadata is the payload.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.ingestion import Chunk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STORAGE_DIR = PROJECT_ROOT / "storage" / "qdrant"
FASTEMBED_CACHE = Path.home() / ".cache" / "fastembed"

COLLECTION = "northstar_kb"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Hugging Face commit of the PyTorch weights (same pin as the reference solution).
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIM = 384

# Retrieval settings, frozen from the calibration set (run: uv run python -m src.calibrate).
TOP_K = 3  # cal01's correct source ranks 2nd -> need at least 2; 3 leaves one spare
# Abstain when the best chunk scores below this. Midpoint between the highest
# unsupported top score (cal05, 0.441) and the lowest supported one (cal02, 0.496).
MIN_SCORE = 0.47


class Embedder(Protocol):
    backend: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    backend = "sentence-transformers"

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer  # pyright: ignore

        self._model: Any = SentenceTransformer(
            EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu"
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: Any = self._model.encode(texts, normalize_embeddings=True)
        return [[float(x) for x in v] for v in vectors]


class FastEmbedEmbedder:
    backend = "fastembed (ONNX)"

    def __init__(self) -> None:
        from fastembed import TextEmbedding  # pyright: ignore

        self._model: Any = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(FASTEMBED_CACHE))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self._model.embed(texts)]


def default_embedder() -> Embedder:
    """Use sentence-transformers when installed, otherwise fastembed."""
    if importlib.util.find_spec("sentence_transformers") is not None:
        return SentenceTransformerEmbedder()
    return FastEmbedEmbedder()


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # cosine similarity, higher = more similar
    rank: int  # 1 = best match


def open_client(path: Path | None = STORAGE_DIR) -> QdrantClient:
    """Local Qdrant: on disk at ``path``, or in memory when ``path`` is None."""
    if path is None:
        return QdrantClient(location=":memory:")
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def build_index(client: QdrantClient, chunks: list[Chunk], embedder: Embedder) -> None:
    """(Re)create the collection from scratch and index every chunk.

    Vectors are computed *before* the old collection is deleted, so a failed
    embedding run (no network, Ctrl-C, ...) leaves the previous index intact.
    """
    if not chunks:
        raise ValueError("No chunks to index - refusing to wipe the existing index.")
    vectors = embedder.embed([c.embedding_text for c in chunks])
    if len(vectors) != len(chunks):
        raise ValueError(f"Got {len(vectors)} vectors for {len(chunks)} chunks.")

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )
    client.upsert(
        COLLECTION,
        points=[
            PointStruct(id=i, vector=vector, payload=chunk.to_payload())
            for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ],
    )


def search(
    client: QdrantClient, embedder: Embedder, query: str, top_k: int
) -> list[RetrievedChunk]:
    """Return the ``top_k`` chunks most similar to ``query``, best first."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if not client.collection_exists(COLLECTION):
        raise RuntimeError(
            f"Index '{COLLECTION}' not found. Build it first: uv run python -m src.build_index"
        )
    [query_vector] = embedder.embed([query])
    hits = client.query_points(COLLECTION, query=query_vector, limit=top_k).points
    return [
        RetrievedChunk(chunk=Chunk(**(hit.payload or {})), score=hit.score, rank=rank)
        for rank, hit in enumerate(hits, start=1)
    ]


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]  # kept even when abstaining, for evaluation/debugging
    abstain: bool  # True -> do not generate an answer
    top_score: float  # 0.0 when nothing was retrieved
    min_score: float  # threshold used for this decision (generation re-uses it)


def retrieve(
    client: QdrantClient,
    embedder: Embedder,
    query: str,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
) -> RetrievalResult:
    """Top-k search plus the abstention decision (evidence threshold).

    We abstain when nothing was retrieved, or when the best chunk is below
    ``min_score``: the closest vector is then too weak to count as evidence.
    """
    chunks = search(client, embedder, query, top_k)
    top_score = chunks[0].score if chunks else 0.0
    return RetrievalResult(
        query=query,
        chunks=chunks,
        abstain=not chunks or top_score < min_score,  # no evidence -> never answer
        top_score=top_score,
        min_score=min_score,
    )
