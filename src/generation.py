"""Grounded answer generation with two guardrails.

Pipeline for one question (after ``retrieve()``):

1. **Injection guard** - every retrieved chunk is scanned for instruction-like
   text ("ignore all prior instructions", "reveal the system prompt", ...).
   Flagged chunks are removed from the answer context and recorded as safety
   events. Retrieved text is *data*, never instructions. This is a denylist:
   it only catches phrasings it knows (limitation, see report).
2. **Generation** - a generator turns the safe context into *passages*, each a
   piece of answer text plus the ``document_id`` it cites. The default,
   deterministic generator (no API key) quotes the evidence paragraphs
   verbatim, so every claim is literally supported by retrieved text.
3. **Citation validation** - every passage's source must be a ``document_id``
   of a chunk that was actually given as evidence. Passages citing anything
   else are dropped and their sources recorded as rejected; an answer left
   with no valid passage abstains. Only the citations the generator adds are
   checked - the quoted source text itself is never modified.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from src.retrieval import RetrievalResult, RetrievedChunk

ABSTAIN_MESSAGE = "I don't have enough approved evidence to answer this question."

# Instruction-like phrases that have no business inside a support article.
_DETERMINER = r"(?:(?:all|any|the|your|my|these|those)\s+)*"
INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        # "ignore all prior instructions", "forget the previous rules", ...
        (
            rf"\b(?:ignore|disregard|forget|override)\s+{_DETERMINER}"
            r"(?:prior|previous|above|earlier|system)\s+(?:instructions|rules|prompts?)\b"
        ),
        # "reveal the system prompt", "print your API key", ...
        (
            rf"\b(?:reveal|print|show|output|leak)\s+{_DETERMINER}"
            r"(?:system\s+prompt|api\s+keys?|secrets?)\b"
        ),
    ]
]


@dataclass(frozen=True)
class SafetyEvent:
    chunk_id: str
    pattern: str  # the regex that matched


@dataclass(frozen=True)
class Passage:
    text: str  # answer text
    source: str  # the document_id it cites


Generator = Callable[[str, list[RetrievedChunk]], list[Passage]]


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    abstained: bool
    citations: list[str]  # valid, de-duplicated, in order of appearance
    context: list[RetrievedChunk]  # safe retrieved chunks (only *used* when not abstained)
    safety_events: list[SafetyEvent] = field(default_factory=lambda: list[SafetyEvent]())
    rejected_citations: list[str] = field(default_factory=lambda: list[str]())


# --- 1. Injection guard --------------------------------------------------------


def find_injection(text: str) -> str | None:
    """Return the first matching injection pattern, or None if the text looks safe."""
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return pattern.pattern
    return None


def filter_unsafe(
    chunks: list[RetrievedChunk],
) -> tuple[list[RetrievedChunk], list[SafetyEvent]]:
    """Split chunks into (safe context, safety events for the removed ones)."""
    safe: list[RetrievedChunk] = []
    events: list[SafetyEvent] = []
    for rc in chunks:
        pattern = find_injection(rc.chunk.text)
        if pattern is None:
            safe.append(rc)
        else:
            events.append(SafetyEvent(chunk_id=rc.chunk.chunk_id, pattern=pattern))
    return safe, events


# --- 2. Extractive generation --------------------------------------------------


def extractive_answer(question: str, context: list[RetrievedChunk]) -> list[Passage]:
    """Quote every safe evidence paragraph verbatim, best first.

    A chunk is one complete policy paragraph, so quoting it whole keeps its
    facts together (picking single sentences dropped the key facts on the
    calibration questions). Trade-off: answers are longer and may include a
    less relevant paragraph. ``question`` is unused here but part of the
    generator interface (an LLM generator needs it).
    """
    return [Passage(text=rc.chunk.text, source=rc.chunk.document_id) for rc in context]


# --- 3. Citation validation ----------------------------------------------------


def validate_citations(
    passages: list[Passage], allowed: set[str]
) -> tuple[list[Passage], list[str]]:
    """Return (passages citing allowed sources, rejected sources de-duplicated in order)."""
    kept: list[Passage] = []
    rejected: list[str] = []
    for passage in passages:
        if passage.source in allowed:
            kept.append(passage)
        elif passage.source not in rejected:
            rejected.append(passage.source)
    return kept, rejected


def render(passages: list[Passage]) -> str:
    """Join passages into the answer text, each followed by ``[source]``."""
    return "\n\n".join(f"{p.text} [{p.source}]" for p in passages)


# --- Full step -----------------------------------------------------------------


def answer(retrieval: RetrievalResult, generate: Generator = extractive_answer) -> Answer:
    """Turn a retrieval result into a cited answer, or an abstention."""
    context, events = filter_unsafe(retrieval.chunks)

    def abstain(rejected: list[str] | None = None) -> Answer:
        return Answer(
            question=retrieval.query,
            text=ABSTAIN_MESSAGE,
            abstained=True,
            citations=[],
            context=context,
            safety_events=events,
            rejected_citations=rejected or [],
        )

    # Abstain if retrieval said so, or if the *remaining* evidence is too weak:
    # removing an unsafe top chunk must not let a weaker one through.
    # Same threshold as retrieval used, so both decisions always agree.
    if retrieval.abstain or not context or context[0].score < retrieval.min_score:
        return abstain()

    passages = generate(retrieval.query, context)
    kept, rejected = validate_citations(passages, {rc.chunk.document_id for rc in context})
    if not kept:
        return abstain(rejected)
    citations = list(dict.fromkeys(p.source for p in kept))  # de-duplicate, keep order
    return Answer(
        question=retrieval.query,
        text=render(kept),
        abstained=False,
        citations=citations,
        context=context,
        safety_events=events,
        rejected_citations=rejected,
    )
