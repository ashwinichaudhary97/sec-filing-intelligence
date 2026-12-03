# Project Progress

Last updated: 2026-12-04

## Development Rules

- Correctness and a working RAG system first.
- Simple implementation without overengineering.
- Existing libraries instead of custom algorithms.
- No LangChain or LlamaIndex.
- Verified assumptions and library APIs.
- No overfitting or held-out test leakage.
- PowerShell locally and Kaggle for heavy computation.
- Only meaningful project-specific failures in the failure log.
- Completed work documented in past tense.
- Future work documented in future tense.
- Completion recorded only after verification.

## Roadmap

- [x] Phase 0: Environment setup
- [x] Phase 1: SEC2MD exploration
- [x] Phase 2: Corpus preparation
- [ ] Phase 3: Benchmark construction
- [x] Phase 4: Embedding and indexing
- [x] Phase 5: Baseline retrieval
- [ ] Phase 6: Advanced retrieval
- [ ] Phase 7: Generation and citations
- [ ] Phase 8: Financial reasoning
- [ ] Phase 9: Final evaluation
- [ ] Phase 10: UI and deployment
- [ ] Phase 11: Documentation and release

## Phase 0: Environment Setup

- Configured Python, uv, Git, Ruff and pytest.
- Configured GitHub Actions.
- Checked cloud account availability.
- Passed local tests and CI.

## Phase 1: SEC2MD Exploration

- Processed Apple's FY2025 10-K.
- Explored native chunking and financial table preservation.
- Verified sampled financial values and source traceability.
- Passed local tests and CI.

## Phase 2: Corpus Preparation

- Acquired and verified 60 filings across 20 companies.
- Parsed and froze the complete document corpus.
- Included elements outside extracted sections.
- Verified the selected embedding tokenizer.
- Corrected oversized chunks without silent truncation.
- Froze 28,185 retrieval chunks.
- Verified source coverage and byte-for-byte reproducibility.
- Passed 22 automated tests.
- Cleaned the repository and passed GitHub CI.

## Future Work

- The benchmark will contain 40 development and 40 held-out
  questions.
- Retrieval quality will be evaluated using Recall@5.

## Phase 3 - Development Benchmark

- Defined the benchmark schema and validation rules.
- Constructed and screened 50 development question candidates.
- Completed multiple rounds of rigorous manual verification
  of all 40 retained questions, answers and source evidence.
- Validated and froze the final development benchmark.
- Recorded the benchmark hash and accepted distribution deviations.
- Deferred held-out construction until after the initial
  dense retrieval evaluation.
- Retained the held-out set exclusively for final evaluation.

Phase 3 remained partially complete pending held-out
benchmark construction.

## Phase 4 - Embedding and Vector Indexing (Completed)

- Verified the frozen corpus and embedding configuration.
- Established a locked GPU embedding environment.
- Generated and preserved 28,185 dense embeddings.
- Verified chunk-to-vector alignment and artifact integrity.
- Created the Qdrant collection and uploaded all points.
- Verified every uploaded point ID and payload.
- Verified sampled vectors, collection persistence, dense search,
  and metadata filtering.
- Preserved the embedding and indexing manifests.

Next: Phase 5 - Baseline Dense Retrieval.

## Phase 5 - Dense retrieval baseline

- Implemented dense retrieval and automated evidence scoring.
- Executed all 40 development questions locally using CPU inference.
- Obtained Recall@5 of 48.53% and Recall@10 of 61.76%.
- Repeated the benchmark and obtained identical retrieval scores.
- Added evaluator regression tests and preserved baseline results.




## Phase 6 - Advanced retrieval

- Implemented BM25, hybrid retrieval and metadata filtering.
- Evaluated reranking and candidate depth.
- Audited retrieval failures and financial table context.
- Rebuilt and indexed the v2 chunk corpus.
- Compared embedding models, focused queries and RRF settings.
- Retained BGE-small and default RRF.
- Obtained Recall@5 of 80.88% and Recall@10 of 83.82%.
- Reproduced recall through deterministic evidence-span evaluation.
- Implemented and smoke-tested the final live retriever.
- Passed 108 tests across both environments.
- Consolidated experimental results.

Local implementation and validation were completed.
Repository CI verification remained pending.

Next: Phase 7 - Generation and citations.
