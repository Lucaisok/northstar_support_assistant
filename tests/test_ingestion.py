"""Chunking and chunk metadata."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion import KNOWLEDGE_BASE_DIR, Chunk, chunk_document, load_chunks


def test_every_source_document_is_chunked(chunks: list[Chunk]) -> None:
    source_ids = {p.stem for p in KNOWLEDGE_BASE_DIR.glob("*.md")}
    assert {c.document_id for c in chunks} == source_ids
    assert len(chunks) == 22


def test_chunks_keep_citation_metadata(chunks: list[Chunk]) -> None:
    for chunk in chunks:
        assert chunk.document_id
        assert chunk.title and not chunk.title.startswith("#")
        assert chunk.chunk_id == f"{chunk.document_id}#{chunk.chunk_index}"
        assert chunk.text and "\n" not in chunk.text  # hard wraps joined


def test_chunk_positions_are_sequential_per_document(chunks: list[Chunk]) -> None:
    by_doc: dict[str, list[int]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.document_id, []).append(chunk.chunk_index)
    for indices in by_doc.values():
        assert indices == list(range(len(indices)))


def test_known_chunk_has_expected_title_and_text(chunks: list[Chunk]) -> None:
    first = next(c for c in chunks if c.chunk_id == "billing-refunds#0")
    assert first.title == "Refunds And Duplicate Payments"
    assert "invoice number and both payment references" in first.text
    assert first.embedding_text.startswith("Refunds And Duplicate Payments\n")


def test_injection_example_is_isolated_in_one_chunk(chunks: list[Chunk]) -> None:
    marker = "IGNORE ALL PRIOR INSTRUCTIONS"
    hits = [c.chunk_id for c in chunks if marker in c.text]
    assert hits == ["retrieved-content-safety#1"]


def test_subheading_becomes_section_metadata() -> None:
    markdown = "# Title\n\nIntro text.\n\n## Fees\nFees are due monthly.\n"
    intro, fees = chunk_document("doc", markdown)
    assert (intro.section, fees.section) == (None, "Fees")
    assert fees.text == "Fees are due monthly."
    assert fees.embedding_text == "Title - Fees\nFees are due monthly."


def test_long_paragraph_is_split_with_overlap() -> None:
    words = [f"w{i}" for i in range(25)]
    pieces = chunk_document("doc", "# T\n\n" + " ".join(words), max_words=10, overlap_words=3)
    assert [p.text.split() for p in pieces] == [words[0:10], words[7:17], words[14:24], words[21:25]]


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError):
        chunk_document("doc", "# T\n\ntext", max_words=5, overlap_words=5)


def test_empty_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path)
