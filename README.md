# SEC Filing Intelligence

A financial retrieval-augmented generation project focused on SEC 10-K filings.

## Project Status

The document processing, embedding, indexing and retrieval pipelines were implemented and verified. Answer generation and source citations remained pending.

## Corpus

| Metric | Count |
|---|---:|
| Companies | 20 |
| Sector groups | 5 |
| Fiscal years | 2023-2025 |
| SEC 10-K filings | 60 |
| Parsed pages | 7,000 |
| Source elements | 40,602 |
| Retrieval chunks (v2) | 28,211 |

## Retrieval Architecture

    SEC 10-K filings
        -> EdgarTools acquisition
        -> SEC2MD parsing and chunking
        -> Dense and BM25 embeddings
        -> Qdrant Cloud

    User question
        -> Company and fiscal-year scope
        -> Dense and BM25 retrieval
        -> Native reciprocal rank fusion
        -> Cross-encoder reranking
        -> Top 5 evidence chunks

EdgarTools was used for filing acquisition and fiscal-year verification. SEC2MD handled document parsing and native chunking. Lightweight preprocessing preserved financial table context.

BGE-small-en-v1.5 generated dense embeddings. Qdrant BM25 provided sparse retrieval, and native reciprocal rank fusion combined both retrieval methods.

The selected retriever applied temporal metadata filtering, retrieved 50 fused candidates and reranked them using BGE-reranker-base.

## Development Benchmark

The development benchmark contained 40 manually verified questions, including 34 answerable and 6 unanswerable questions.

Questions covered narrative disclosures, financial figures, cross-year comparisons, cross-company comparisons, multi-section evidence and calculations.

The benchmark was frozen before retrieval experiments.

## Retrieval Results

| Configuration | Recall@5 | Recall@10 |
|---|---:|---:|
| Dense baseline | 48.53% | 61.76% |
| Hybrid RRF | 61.76% | 72.06% |
| Filtered hybrid | 67.65% | 72.06% |
| Temporal hybrid | 72.06% | 77.94% |
| Final reranked retrieval | 80.88% | 83.82% |

The final configuration improved Recall@5 by 32.35 percentage points over the dense baseline.

Candidate Recall@50 reached 91.18% before reranking.

Retrieval scores were calculated over answerable development questions. Evidence matching required filing identity, source provenance and supporting content.

A retrospective evidence-span evaluation verified all 69 annotated source locations and reproduced the original recall scores.

These results represented development performance rather than held-out performance.

## Validation and Limitations

- Verified all 60 parsed filings.
- Retained all 40,602 source element IDs.
- Verified the 512-token embedding limit.
- Verified dense and sparse indexing.
- Executed the final live retrieval pipeline.
- Passed 100 lightweight and 8 retrieval-runtime tests.

Source coverage did not establish complete semantic preservation of financial tables. Temporal filtering could exclude relevant comparative disclosures from other filing years.

The final CPU smoke test took approximately 30 seconds, with reranking accounting for most of the latency. Production GPU latency remained unverified.

## Repository Structure

| Directory | Purpose |
|---|---|
| configs | Corpus and embedding configuration |
| src | Application implementation |
| scripts | Processing, indexing and evaluation commands |
| tests | Lightweight regression tests |
| environments | Locked embedding and retrieval runtimes |
| data/benchmark | Development benchmark |
| data/manifests | Artifact metadata and integrity hashes |
| results | Primary evaluation results |
| results/experiments | Archived experimental results |

Raw filings, generated embeddings and processed artifacts were excluded from Git.

## Local Setup

Python 3.11 and uv were used for dependency management.

    uv sync --locked
    uv run --locked ruff check .
    uv run --locked pytest -q

The retrieval runtime was isolated from the lightweight development environment.

    uv sync --locked --project environments/retrieval

## Future Work

- Implement grounded answer generation and source citations.
- Evaluate financial reasoning and abstention.
- Construct and freeze an independent held-out benchmark before final evaluation.
- Build a Gradio interface.
- Deploy using Hugging Face and Qdrant Cloud.
- Complete artifact distribution and fresh-clone reproduction instructions.
