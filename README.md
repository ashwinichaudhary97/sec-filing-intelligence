# SEC Filing Intelligence

A financial RAG project focused on SEC 10-K filings.

## Planned Scope

- 60 SEC 10-K filings
- 20 companies across 5 sector groups
- 3 fiscal years
- 40 development questions
- 40 held-out test questions
- Primary retrieval metric: Recall@5

## Project Status

The development environment was configured using Python 3.11
and uv. Ruff, pytest and GitHub Actions were configured.

Apple's FY2025 10-K was downloaded using EdgarTools and
processed using SEC2MD.

Section-aware chunking was implemented using SEC2MD's native
chunker. A small preprocessing layer preserved financial table
titles, units, year headers and preceding row-group headings
when tables were split.

## Initial Validation

- 23 sections were processed into 128 chunks.
- All 277 unique section elements were covered.
- All 458 rows across 49 standard section tables were preserved.
- 22 sampled financial values matched the original SEC HTML.
- 391 source references were checked without mapping errors.
- All 12 unit tests passed.

These results were obtained from one filing.

## Future Work

The corpus will be expanded to 60 filings.

Front matter will be included where relevant, and chunk sizes
will be checked against the selected embedding model's tokenizer.

Retrieval methods will be evaluated using development and
held-out test questions.

Deployment will target Hugging Face ZeroGPU, Gradio and
Qdrant Cloud, subject to compatibility and resource limits.
