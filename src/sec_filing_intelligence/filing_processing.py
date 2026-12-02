"""Parse SEC filings and extract their document structure."""

from pathlib import Path

from sec2md import extract_sections, parse_filing
from sec2md.models import Page, Section


def parse_document(raw_path: Path) -> tuple[list[Page], list[Section]]:
    """Parse a local 10-K filing and extract its sections."""
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)

    source = raw_path.read_bytes()

    if not source.strip():
        raise ValueError(f"Empty filing: {raw_path}")

    pages = parse_filing(
        source,
        include_elements=True,
        embed_images=False,
    )

    if not pages:
        raise ValueError(f"No parsed pages: {raw_path}")

    sections = extract_sections(pages, filing_type="10-K")

    return pages, sections
