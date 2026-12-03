# SEC Filing Intelligence

A financial RAG project focused on SEC 10-K filings.

## Project Status

The development environment and document processing pipeline
were completed. The retrieval corpus was frozen and its
byte-for-byte reproducibility was verified.

## Corpus

| Metric | Count |
| --- | ---: |
| Companies | 20 |
| Sector groups | 5 |
| Fiscal years | 2023-2025 |
| SEC 10-K filings | 60 |
| Parsed pages | 7,000 |
| Source elements | 40,602 |
| Table elements | 8,294 |
| Retrieval chunks | 28,185 |

## Document Processing

EdgarTools was used to acquire filings and verify fiscal-year
metadata. SEC2MD was used for parsing and native chunking.

Full-document chunking retained elements outside extracted
sections. A small preprocessing layer restored financial
table context during native splitting.

Chunk lengths were checked using the pinned BGE tokenizer.
Oversized chunks were corrected using native block boundaries
and tokenizer-aware splitting.

Source references, filing metadata and available section
metadata were retained.

## Validation

- All 60 parsed filings were verified.
- All 40,602 source element IDs were covered.
- Content coverage screening reported zero flags.
- All 28,185 chunks met the 512-token embedding limit.
- Only 96 native chunks required overflow correction.
- Regeneration produced an identical chunk artifact hash.
- All 22 automated tests passed.

Content coverage screening did not establish complete
semantic preservation or verify every financial table
relationship against the original HTML.

Corrected fragments retained parent-level provenance.

## Technology

- Python 3.11 and uv
- EdgarTools
- SEC2MD
- Hugging Face Tokenizers
- Semantic Text Splitter
- BAAI/bge-small-en-v1.5
- Ruff, pytest and GitHub Actions

## Local Setup

Python 3.11 and uv were used for the local environment.

    uv sync --locked
    uv run --locked ruff check .
    uv run --locked pytest -q

Corpus configurations and manifests were retained in Git.
Raw filings and generated artifacts were excluded.

## Future Work

The benchmark will contain 40 development questions and
40 held-out test questions.

Dense, sparse and hybrid retrieval will be evaluated using
Recall@5 as the primary metric. Reranking and grounded answer
generation will be evaluated afterward.

Deployment will target Gradio, Hugging Face ZeroGPU and
Qdrant Cloud, subject to compatibility and resource limits.

## Development Benchmark

A 40-question development benchmark was constructed from
the frozen corpus of 60 annual filings across 20 companies.

All 40 questions, reference answers and supporting evidence
underwent multiple rounds of rigorous manual verification
by the project author. Automated checks validated the
benchmark schema, evidence references and artifact integrity.

The final set contained 34 answerable and 6 unanswerable
questions covering narrative, numerical, cross-year,
cross-company, multi-section and calculation tasks.

The development benchmark was frozen before retrieval
experiments. Its SHA-256 hash was recorded in the benchmark
manifest.

### Future evaluation

The held-out benchmark will be constructed after the initial
dense retrieval evaluation and development benchmark quality
assessment. It will remain independent of model-specific
retrieval failures and will not be used for system tuning.

## Dense Embedding and Indexing

Generated 28,185 normalized, 384-dimensional FP32 embeddings
using BAAI/bge-small-en-v1.5 at a pinned model revision.
Used a locked Python 3.11.9 environment on a Kaggle Tesla T4 GPU.

Stored all embeddings and complete chunk payloads in Qdrant Cloud
using cosine similarity, deterministic point IDs, and metadata
indexes for ticker, fiscal year, and accession.

Verified artifact hashes, chunk-to-vector alignment, remote point
count, all uploaded point IDs and payloads, sampled stored vectors,
collection persistence, dense search, and metadata filtering.

Preserved the embedding and indexing manifests in data/manifests.
Kept the generated vector matrix and processed corpus outside Git.

Reserved sparse vector configuration for future hybrid retrieval.
Retrieval quality will be evaluated against the development benchmark.

## Dense retrieval baseline

The dense baseline used BAAI/bge-small-en-v1.5 and Qdrant cosine similarity search over 28,185 chunks. All 40 development questions were executed locally using CPU inference, without metadata filtering, query rewriting, or reranking.

| Metric | Result |
|---|---:|
| Recall@5 | 48.53% |
| Recall@10 | 61.76% |
| MRR@10 | 0.3756 |
| Complete Evidence@5 | 35.29% |
| Mean retrieval latency | 355.88 ms |

Retrieval metrics were calculated over 34 answerable questions. Six unanswerable questions were excluded from retrieval scoring.

Evidence matching required the correct filing accession, overlapping source-element IDs, and normalized supporting text within the retrieved chunk. This conservative method could undercount equivalent or fragmented evidence.

Two local executions produced identical retrieval scores.

The baseline was executed with:

    uv sync --locked --project environments/retrieval
    uv run --locked --project environments/retrieval python scripts/evaluate_dense.py

Qdrant credentials were entered interactively. Aggregate results were saved in results/dense_baseline_v1.json.
