"""Shared fixtures: a fast fake embedder and an in-memory Qdrant index."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator

import pytest
from qdrant_client import QdrantClient

from src.ingestion import Chunk, load_chunks
from src.retrieval import EMBEDDING_DIM, Embedder, build_index, default_embedder, open_client


class HashEmbedder:
    """Deterministic bag-of-words embedder for tests (no model download).

    Each word is hashed into one of 384 buckets; texts sharing words get
    similar vectors. Good enough to test indexing/search plumbing, not quality.
    """

    backend = "hash (tests only)"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * EMBEDDING_DIM
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % EMBEDDING_DIM
                vector[bucket] += 1.0
            norm = math.sqrt(sum(x * x for x in vector)) or 1.0
            vectors.append([x / norm for x in vector])
        return vectors


@pytest.fixture(scope="session")
def chunks() -> list[Chunk]:
    return load_chunks()


@pytest.fixture
def hash_embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def memory_client() -> Iterator[QdrantClient]:
    client = open_client(None)
    yield client
    client.close()


@pytest.fixture
def indexed_client(
    memory_client: QdrantClient, chunks: list[Chunk], hash_embedder: HashEmbedder
) -> QdrantClient:
    build_index(memory_client, chunks, hash_embedder)
    return memory_client


@pytest.fixture(scope="session")
def real_embedder() -> Embedder:
    """The real MiniLM model (downloaded once, then cached)."""
    return default_embedder()
