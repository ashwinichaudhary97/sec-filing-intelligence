"""Build a persistent parsed corpus for retrieval experiments."""

import hashlib
import json
from pathlib import Path

from sec_filing_intelligence.filing_processing import parse_document


def file_hash(path: Path) -> str:
    """Return the SHA-256 hash of a file."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build_parsed_corpus(
    manifest_path: Path,
    output_dir: Path,
    tickers: tuple[str, ...],
) -> list[dict]:
    """Parse selected filings and preserve document structure."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    selected = [record for record in manifest if record["ticker"] in tickers]

    expected = {(ticker, year) for ticker in tickers for year in (2023, 2024, 2025)}

    actual = {(record["ticker"], record["fiscal_year"]) for record in selected}

    if actual != expected or len(selected) != len(expected):
        raise ValueError("Unexpected baseline corpus selection")

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for metadata in selected:
        raw_path = Path(metadata["raw_path"])

        if file_hash(raw_path) != metadata["sha256"]:
            raise ValueError(f"Raw file hash mismatch: {raw_path}")

        pages, sections = parse_document(raw_path)

        document = {
            "metadata": metadata,
            "pages": [page.model_dump(mode="json") for page in pages],
            "sections": [section.model_dump(mode="json") for section in sections],
        }

        path = output_dir / f"{metadata['accession']}.json"

        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(document, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_path.replace(path)

        element_count = sum(len(page.elements or []) for page in pages)

        results.append(
            {
                **metadata,
                "parsed_path": path.as_posix(),
                "parsed_sha256": file_hash(path),
                "page_count": len(pages),
                "element_count": element_count,
                "section_count": len(sections),
                "unclassified_sections": sum(
                    section.item is None for section in sections
                ),
            }
        )

        print(
            f"[{len(results)}/{len(selected)}] "
            f"{metadata['ticker']} FY{metadata['fiscal_year']} | "
            f"{len(pages)} pages | {element_count} elements",
            flush=True,
        )

    return results
