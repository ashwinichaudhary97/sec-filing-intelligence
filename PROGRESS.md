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

## Phase 1: SEC2MD Exploration

- [x] Verified SEC2MD and EdgarTools APIs.
- [x] Downloaded Apple's FY2025 10-K.
- [x] Parsed the filing into Markdown and page metadata.
- [x] Verified sections and sampled financial values.
- [x] Implemented structure-preserving section chunking.
- [x] Verified source references and filing URLs.
- [ ] Completed documentation, commit and CI verification.

### Libraries

- SEC2MD: 0.1.25
- EdgarTools: 6.5.0

### Sample Filing

- Company: Apple Inc.
- Ticker: AAPL
- Fiscal year: 2025
- Accession: 0000320193-25-000079
- Filing date: 2025-10-31
- Report period: 2025-09-27

### Parsing Results

- 60 parsed pages
- 23 extracted sections
- 293 original elements
- 277 unique section elements

### Chunking

Section-aware chunking was implemented using SEC2MD's
native chunker.

Financial table context was separated before splitting
and restored afterward. Titles, units, year headers and
preceding row-group headings were retained.

Table-labelled audit narrative was processed as text.

The original parsed filing was retained for source verification.

### Initial Chunking Configuration

- Chunk size: 512 estimated tokens
- Chunk overlap: 128 estimated tokens
- Maximum table size: 400 estimated tokens

These settings were used for initial exploration and
were not selected through retrieval evaluation.

### Validation Results

| Metric | Result |
|---|---:|
| Sections | 23 |
| Chunks | 128 |
| Table-containing chunks | 57 |
| Standard section tables checked | 49 |
| Split tables | 9 |
| Unique table fragments | 66 |
| Original table rows | 458 |
| Recovered table rows | 458 |
| Unique section elements covered | 277/277 |
| Full-document element coverage | 94.54% |
| Financial values checked against HTML | 22 |
| Source references checked | 391 |
| Unique chunk IDs | 128 |
| Maximum estimated chunk tokens | 631 |
| Chunks above 512 estimated tokens | 21 |
| Unit tests passed | 12 |

### Findings

Native table splitting lost important financial context.

The context-preserving approach reduced the maximum
estimated chunk size from 1551 to 631 tokens.

Sixteen original elements were outside the extracted
sections. These included cover-page information,
introductory disclosures, the table of contents and
an Item 15 heading.

Two elements were shared across Items 11 through 14.

The primary document URL was obtained directly from
EdgarTools using filing.filing_url.

### Limitations

Only one filing was tested.

Row-group detection used a conservative heading heuristic.
Narrative detection used the presence of Markdown table rows.

Financial accuracy checks covered sampled values rather
than every value in the filing.

Retrieval quality and actual embedding token limits
were not evaluated.

## Current Status

- Phase 0 was completed.
- Phase 1 technical exploration was completed.
- Phase 1 commit and CI verification remained pending.

## Future Work

Phase 2 will prepare the filing corpus and metadata.

Relevant front matter will be included, and the table
of contents will be excluded from retrieval.

The chunking pipeline will be checked on additional
companies before processing the full corpus.

Embedding token limits and retrieval effectiveness
will be evaluated in later phases.
