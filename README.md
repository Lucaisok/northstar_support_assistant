# Northstar Support Assistant: Local RAG Pipeline

A local-first retrieval-augmented generation (RAG) assistant for the fictional Northstar support team. It answers only from the approved knowledge base, cites its sources as `[document-id]`, abstains when the evidence is weak, and treats instructions found inside retrieved documents as untrusted data.

- **Assignment brief:** [project-description.md](project-description.md)
- **Evaluation report** (results, threshold evidence, failure analysis, recommendations, submission questions): [reports/evaluation_report.md](reports/evaluation_report.md)
- **Development log and design decisions:** [DEVELOPMENT.md](DEVELOPMENT.md)

## Results at a glance

Final evaluation on `data/evaluation/questions.json` (16 questions), with settings frozen on the calibration set:

| recall@3 | MRR | decision accuracy | answer relevance | faithfulness |
|---|---|---|---|---|
| 1.00 | 0.96 | 0.94 (15/16) | 0.92 | 1.00 |

**Verdict:** suitable as a prototype or supervised pilot, not for unsupervised live support. See the [report](reports/evaluation_report.md) for the reasons and the evidence.

## How it works

```mermaid
flowchart LR
    A["data/knowledge_base/*.md"] --> B["Paragraph chunks<br>+ metadata"]
    B --> C["MiniLM embeddings<br>→ Qdrant (local, on disk)"]
    Q["Question"] --> R["Top-3 retrieval"]
    C --> R
    R --> G{"Top score ≥ 0.47?"}
    G -->|No| X["Abstain"]
    G -->|Yes| S["Injection guard<br>(drop unsafe chunks)"]
    S --> E["Extractive answer:<br>quote chunks + [document-id]"]
    E --> V["Citation validation"]
```

| Stage | Choice |
|---|---|
| Chunking | Paragraph-aware, 1 paragraph = 1 chunk. Headings become `title` / `section` metadata. Paragraphs over 120 words would be split with a 20-word overlap. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-d, revision pinned). The fastembed ONNX backend is used on Intel Macs. |
| Vector store | Qdrant local mode in `storage/qdrant/`, cosine distance, no server or Docker |
| Retrieval | `TOP_K = 3`. Abstain if the top-1 score is below `MIN_SCORE = 0.47`, chosen on `calibration.json` only. |
| Generation | Deterministic **extractive** mode, no API key: retrieved paragraphs are quoted verbatim, each followed by its `[document-id]` |
| Guardrails | A regex injection guard removes chunks that contain instructions, and citation validation rejects any source that wasn't retrieved |

## Setup (fresh environment)

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/) ≥ 0.11.26. uv installs Python 3.13 automatically from [`.python-version`](.python-version).

```bash
git clone <repo-url>
cd <repo-folder>
uv sync          # creates .venv/ and installs locked dependencies
```

No API keys or `.env` file are needed: the pipeline in `src/` is fully local and deterministic. (`.env.example` belongs to the course template and the reference solution in `solution/`.) The first run downloads the embedding model (about 90 MB) and caches it.

## Commands

Run everything from the project root.

| Step | Command | Output |
|---|---|---|
| 1. Build the index | `uv run python -m src.build_index` | Qdrant collection in `storage/qdrant/` and `storage/index_manifest.json`; prints a summary and a sample chunk |
| 2. Ask a question | `uv run python -m src.ask "How quickly does a password reset link expire?"` | Answer with citations, plus the evidence used |
| 3. Calibrate the threshold | `uv run python -m src.calibrate` | Top-1 scores on `calibration.json` and the chosen `MIN_SCORE` |
| 4. Final evaluation | `uv run python -m src.evaluation` | `reports/evaluation_results.json` and `reports/evaluation_results.md` |
| Tests | `uv run pytest tests` | 70 tests: unit tests with a fake embedder, plus integration checks with the real model |
| Type check | `uvx pyright` | Strict mode (configured in `pyproject.toml`) |

Run step 1 before steps 2–4. The index is a derived artifact: delete `storage/` at any time and rebuild it with step 1. Settings (`TOP_K`, `MIN_SCORE`, model) are constants in [src/retrieval.py](src/retrieval.py).

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs `uv sync --locked`, pyright and pytest on every pull request to `main`.

## Project layout

```text
data/
  knowledge_base/      10 approved support documents (read-only)
  evaluation/          calibration.json (tuning), questions.json (final eval)
src/
  ingestion.py         load Markdown, paragraph chunking, metadata
  retrieval.py         embeddings, Qdrant index, top-k + abstention threshold
  build_index.py       CLI: rebuild the index from the sources
  calibrate.py         CLI: threshold selection on the calibration set
  generation.py        injection guard, extractive answer, citation validation
  ask.py               CLI: one question end to end
  evaluation.py        CLI: final evaluation and metrics
tests/                 pytest suite
reports/               evaluation report and raw results
solution/              course reference implementation (not used by src/)
```

## Known limitations

These are covered in detail in the [report](reports/evaluation_report.md).

- A single cosine threshold with a narrow calibration margin (0.055). One supported question was wrongly abstained (q09).
- No check that a retrieved policy actually *applies*: nearby-but-unsupported requests can score above the threshold.
- The injection guard is a regex denylist.
- Answers are concatenated quotes, not a synthesised reply.
