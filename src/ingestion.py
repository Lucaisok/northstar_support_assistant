"""Load Markdown knowledge-base documents and split them into retrieval chunks.

Chunking strategy
-----------------
* Every source document starts with a single ``# Title`` line followed by short
  paragraphs (25-45 words). Each paragraph is one self-contained policy
  statement, so a **paragraph is the natural chunk unit**.
* Paragraph boundaries (blank lines) are never crossed: mixing two policies in
  one chunk would blur retrieval scores and citations.
* ``##`` sub-headings, if present, are not chunks themselves; they are carried
  as ``section`` metadata of the paragraphs below them.
* A paragraph longer than ``max_words`` is split into word windows of
  ``max_words`` with ``overlap_words`` overlap, so no sentence context is lost
  at window edges. With the supplied corpus no paragraph reaches that limit.
* The text that gets embedded is prefixed with the document title (and
  section), so a short paragraph still carries its topic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"

MAX_WORDS = 120
OVERLAP_WORDS = 20


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<document_id>#<chunk_index>"
    document_id: str  # file stem, e.g. "billing-refunds" -> used for citations
    title: str  # the document's "# " heading
    section: str | None  # nearest "## " heading, if any
    chunk_index: int  # position of the chunk within its document (0-based)
    text: str  # raw paragraph text shown to the generator

    @property
    def embedding_text(self) -> str:
        """Text that is embedded: title (+ section) gives short chunks context."""
        header = self.title if not self.section else f"{self.title} - {self.section}"
        return f"{header}\n{self.text}"

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)


def _split_long(text: str, max_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max_words - overlap_words
    windows: list[str] = []
    for start in range(0, len(words), step):
        windows.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return windows


def chunk_document(
    document_id: str,
    markdown: str,
    max_words: int = MAX_WORDS,
    overlap_words: int = OVERLAP_WORDS,
) -> list[Chunk]:
    """Split one Markdown document into paragraph chunks with metadata."""
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")

    title = document_id
    section: str | None = None
    chunks: list[Chunk] = []

    for block in re.split(r"\n\s*\n", markdown.strip()):
        lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
        # Headings may sit directly above a paragraph without a blank line.
        while lines and lines[0].startswith("#"):
            heading = lines.pop(0)
            level = len(heading) - len(heading.lstrip("#"))
            text = heading.lstrip("#").strip()
            if level == 1:
                title, section = text, None
            else:
                section = text
        if not lines:
            continue
        paragraph = " ".join(lines)  # undo hard line wraps
        for piece in _split_long(paragraph, max_words, overlap_words):
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}#{index}",
                    document_id=document_id,
                    title=title,
                    section=section,
                    chunk_index=index,
                    text=piece,
                )
            )
    return chunks


def load_chunks(
    directory: Path = KNOWLEDGE_BASE_DIR,
    max_words: int = MAX_WORDS,
    overlap_words: int = OVERLAP_WORDS,
) -> list[Chunk]:
    """Load every ``*.md`` source (sorted, unchanged) and return all chunks."""
    paths = sorted(Path(directory).glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No Markdown documents found in {directory}")
    chunks: list[Chunk] = []
    for path in paths:
        chunks.extend(
            chunk_document(path.stem, path.read_text(encoding="utf-8"), max_words, overlap_words)
        )
    return chunks


if __name__ == "__main__":
    from collections import Counter

    all_chunks = load_chunks()
    counts = Counter(c.document_id for c in all_chunks)
    print(f"{len(all_chunks)} chunks from {len(counts)} documents\n")
    for doc_id, n in counts.items():
        print(f"  {doc_id:<28} {n}")
    sample = all_chunks[0]
    print("\nSample chunk metadata:")
    for key, value in sample.to_payload().items():
        print(f"  {key}: {value}")
