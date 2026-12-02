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
and uv. The repository was initialized and pushed to GitHub.

Ruff, pytest and GitHub Actions were configured.
Local checks and the first CI run passed.

## Future Work

The system will use SEC2MD for filing processing and will
evaluate retrieval methods using a held-out benchmark.

Deployment will target Hugging Face ZeroGPU, Gradio and
Qdrant Cloud, subject to compatibility and resource limits.
