# Project Progress

Last updated: 2026-12-02

## Planned Scope

- 60 SEC 10-K filings
- 20 companies across 5 sector groups
- 3 fiscal years
- 40 development questions
- 40 held-out test questions
- Primary metric: Recall@5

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
- Initialized the repository and configured GitHub Actions.
- Checked cloud account availability.
- Passed local tests and CI.

## Phase 1: SEC2MD Exploration

- Downloaded and processed Apple's FY2025 10-K.
- Implemented section-aware, structure-preserving chunking.
- Preserved financial table context during splitting.
- Verified 458 table rows and 22 sampled financial values.
- Verified source traceability.
- Passed local tests and CI.

## Future Work

- The corpus will be expanded to 60 filings.
- Relevant front matter will be included.
- Chunking will be validated across multiple companies.
- Embedding token limits and retrieval quality will be evaluated.
