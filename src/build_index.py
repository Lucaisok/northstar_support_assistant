"""Rebuild the vector index from the source documents.

Usage: ``uv run python -m src.build_index``

Deletes and recreates the Qdrant collection in ``storage/qdrant/`` and writes
``storage/index_manifest.json`` recording how the index was built.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from src.ingestion import KNOWLEDGE_BASE_DIR, MAX_WORDS, OVERLAP_WORDS, load_chunks
from src.retrieval import (
    COLLECTION,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    STORAGE_DIR,
    FastEmbedEmbedder,
    build_index,
    default_embedder,
    open_client,
)

MANIFEST = STORAGE_DIR.parent / "index_manifest.json"


def main() -> None:
    chunks = load_chunks()
    if not chunks:
        raise SystemExit(f"No chunks produced from {KNOWLEDGE_BASE_DIR} - nothing to index.")
    embedder = default_embedder()
    client = open_client(STORAGE_DIR)
    try:
        build_index(client, chunks, embedder)
        indexed = client.count(COLLECTION).count
    finally:
        client.close()  # releases Qdrant's lock on storage/qdrant even on error

    manifest: dict[str, Any] = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_dir": str(KNOWLEDGE_BASE_DIR.relative_to(KNOWLEDGE_BASE_DIR.parents[1])),
        "chunking": {"strategy": "paragraph", "max_words": MAX_WORDS, "overlap_words": OVERLAP_WORDS},
        "embedding_model": EMBEDDING_MODEL,
        "embedding_backend": embedder.backend,
        # fastembed downloads its own ONNX export, so the PyTorch pin does not apply.
        "embedding_revision": None if isinstance(embedder, FastEmbedEmbedder) else EMBEDDING_REVISION,
        "vector_store": "qdrant local mode (on disk)",
        "collection": COLLECTION,
        "dimension": EMBEDDING_DIM,
        "distance": "cosine",
        "points": indexed,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    counts = Counter(c.document_id for c in chunks)
    print(f"Indexed {indexed} chunks from {len(counts)} documents into '{COLLECTION}'")
    for doc_id, n in counts.items():
        print(f"  {doc_id:<28} {n}")
    print("\nSample chunk metadata:")
    for key, value in chunks[0].to_payload().items():
        print(f"  {key}: {value}")
    print(f"\nEmbedding: {EMBEDDING_MODEL} via {embedder.backend}")
    print(f"Manifest:  {MANIFEST.relative_to(STORAGE_DIR.parents[1])}")


if __name__ == "__main__":
    main()
