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
- [ ] Phase 1: SEC2MD exploration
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

- [x] Verified the local system and development tools.
- [x] Initialized the Python project using uv.
- [x] Configured Git and pushed the repository to GitHub.
- [x] Installed Ruff and pytest.
- [x] Passed local linting, formatting and smoke tests.
- [x] Passed the first GitHub Actions CI run.
- [x] Checked cloud account availability.

### Local Environment

- Windows 11, 64-bit
- Windows PowerShell 5.1
- Intel Core i5-10210U
- RAM: 7.83 GB
- Python: 3.11.9
- Git: 2.56.0
- uv: 0.13.3
- Ruff: 0.17.6
- pytest: 9.2.0

### Cloud Access

- Kaggle access was confirmed.
- ZeroGPU eligibility was confirmed by the account holder.
- Qdrant free cluster availability was confirmed.
- The SEC submissions API returned valid JSON in the browser.

Cloud runtime performance and programmatic SEC access
were not tested during this phase.

## Current Status

- Phase 0 setup was completed.
- No project-specific failures were recorded.
- No known blockers were identified.

## Future Work

Phase 1 will explore SEC2MD and EdgarTools using a single
SEC 10-K filing before expanding the corpus.

The final corpus, chunking configuration, models and
cloud resource requirements will be determined through
testing and evaluation.
