# Project Progress

Last updated: 2026-12-02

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
- [ ] Phase 2: Corpus preparation
- [ ] Phase 3: Benchmark construction
- [ ] Phase 4: Embedding and indexing
- [ ] Phase 5: Baseline retrieval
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

## Future Work

- Phase 2 will be closed after repository and CI verification.
- The benchmark will contain 40 development and 40 held-out
  questions.
- Retrieval quality will be evaluated using Recall@5.
