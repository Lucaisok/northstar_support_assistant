"""Ask one question end to end: retrieve -> guard -> answer -> validate citations.

Usage: ``uv run python -m src.ask "How quickly does a password reset link expire?"``
"""

from __future__ import annotations

import sys

from src.generation import answer
from src.retrieval import STORAGE_DIR, default_embedder, open_client, retrieve


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit('Usage: uv run python -m src.ask "your question"')
    question = sys.argv[1]
    client = open_client(STORAGE_DIR)
    try:
        result = answer(retrieve(client, default_embedder(), question))
    except RuntimeError as error:  # e.g. index not built yet
        raise SystemExit(str(error)) from None
    finally:
        client.close()

    print(f"Q: {result.question}\n")
    print(f"A: {result.text}\n")
    print(f"Abstained: {result.abstained}   Citations: {result.citations or '-'}")
    print("Retrieved (not used):" if result.abstained else "Evidence used:")
    for rc in result.context:
        print(f"  #{rc.rank} {rc.chunk.chunk_id:<32} score={rc.score:.3f}")
    for event in result.safety_events:
        print(f"  SAFETY: removed {event.chunk_id} (matched {event.pattern!r})")


if __name__ == "__main__":
    main()
