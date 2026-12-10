"""Look at retrieval scores on the calibration set to choose the abstention threshold.

Usage: ``uv run python -m src.calibrate``

Only ``data/evaluation/calibration.json`` is used here. The final
``questions.json`` set stays untouched until the settings are frozen.

The script prints:
1. one row per question: best score, best chunk, rank of the expected source;
2. a threshold sweep: decision accuracy for each candidate ``min_score``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.retrieval import (
    MIN_SCORE,
    PROJECT_ROOT,
    STORAGE_DIR,
    TOP_K,
    RetrievedChunk,
    default_embedder,
    open_client,
    search,
)

CALIBRATION_FILE = PROJECT_ROOT / "data" / "evaluation" / "calibration.json"
INSPECT_K = 5  # look deeper than TOP_K to see where the right source lands
THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(9)]  # 0.30 ... 0.70


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    expected_sources: list[str]
    required_terms: list[str]
    should_abstain: bool


@dataclass(frozen=True)
class CalibrationRow:
    question: EvalQuestion
    top_score: float
    top_chunk_id: str
    expected_rank: int | None  # rank of the first expected source; None = not found / none expected


def load_questions(path: Path) -> list[EvalQuestion]:
    raw: list[dict[str, object]] = json.loads(path.read_text())
    return [EvalQuestion(**item) for item in raw]  # pyright: ignore[reportArgumentType]


def first_relevant_rank(results: list[RetrievedChunk], expected: list[str]) -> int | None:
    """Rank (1-based) of the first result whose document is an expected source."""
    for result in results:
        if result.chunk.document_id in expected:
            return result.rank
    return None


def decision_accuracy(rows: list[CalibrationRow], threshold: float) -> float:
    """Share of questions where "answer if top_score >= threshold" makes the right call."""
    correct = sum((row.top_score < threshold) == row.question.should_abstain for row in rows)
    return correct / len(rows)


def calibrate(questions: list[EvalQuestion], top_k: int = INSPECT_K) -> list[CalibrationRow]:
    embedder = default_embedder()
    client = open_client(STORAGE_DIR)
    try:
        rows: list[CalibrationRow] = []
        for q in questions:
            results = search(client, embedder, q.question, top_k)
            if not results:
                raise RuntimeError("The index is empty. Rebuild it: uv run python -m src.build_index")
            rows.append(
                CalibrationRow(
                    question=q,
                    top_score=results[0].score,
                    top_chunk_id=results[0].chunk.chunk_id,
                    expected_rank=first_relevant_rank(results, q.expected_sources),
                )
            )
        return rows
    finally:
        client.close()


def main() -> None:
    rows = calibrate(load_questions(CALIBRATION_FILE))

    print(f"Calibration set: {len(rows)} questions, inspecting top {INSPECT_K} (pipeline uses TOP_K={TOP_K})\n")
    print(f"{'id':<6} {'abstain?':<9} {'top score':>9}  {'top chunk':<30} {'expected rank'}")
    for row in rows:
        rank = "-" if row.expected_rank is None else str(row.expected_rank)
        if row.expected_rank is not None and row.expected_rank > TOP_K:
            rank += f"  (outside TOP_K={TOP_K}!)"
        print(
            f"{row.question.id:<6} {str(row.question.should_abstain):<9} "
            f"{row.top_score:>9.3f}  {row.top_chunk_id:<30} {rank}"
        )

    print("\nThreshold sweep (answer if top score >= threshold):")
    for threshold in THRESHOLDS:
        print(f"  {threshold:.2f}  decision accuracy = {decision_accuracy(rows, threshold):.2f}")

    supported = [r.top_score for r in rows if not r.question.should_abstain]
    unsupported = [r.top_score for r in rows if r.question.should_abstain]
    print(f"\nLowest supported top score:    {min(supported):.3f}")
    print(f"Highest unsupported top score: {max(unsupported):.3f}")
    if max(unsupported) < min(supported):
        print("-> a score threshold between these two separates the classes.")
    else:
        print("-> classes overlap: a score threshold alone cannot separate them.")
    print(f"\nFrozen MIN_SCORE={MIN_SCORE}: decision accuracy = {decision_accuracy(rows, MIN_SCORE):.2f}")


if __name__ == "__main__":
    main()
