"""Acquire SEC filings and validate their metadata."""

from pathlib import Path

from edgar import Company


def acquire_filing(
    ticker: str,
    cik: int,
    fiscal_year: int,
    accession: str,
    sector: str,
    raw_dir: Path,
) -> dict:
    """Acquire a verified annual filing and return its metadata."""
    company = Company(cik)

    filing = company.get_filings(
        form="10-K",
        accession_number=accession,
        amendments=False,
    ).latest()

    if filing is None:
        raise ValueError(f"{ticker} FY{fiscal_year}: Filing not found")

    if filing.accession_no != accession or int(filing.cik) != cik:
        raise ValueError(f"{ticker}: Filing identity mismatch")

    xbrl = filing.xbrl()

    if xbrl is None:
        raise ValueError(f"{ticker}: XBRL unavailable")

    info = xbrl.entity_info

    checks = {
        "fiscal_year": int(info["fiscal_year"]) == fiscal_year,
        "cik": int(info["identifier"]) == cik,
        "fiscal_period": info["fiscal_period"] == "FY",
        "document_type": info["document_type"] == "10-K",
        "amendment": info["amendment"] is False,
        "report_period": (
            str(info["document_period_end_date"]) == str(filing.period_of_report)
        ),
    }

    failed = [name for name, passed in checks.items() if not passed]

    if failed:
        raise ValueError(f"{ticker} FY{fiscal_year}: {failed}")

    path = raw_dir / ticker / str(fiscal_year) / f"{accession}.html"

    if path.exists():
        html = path.read_text(encoding="utf-8")
    else:
        html = filing.html()

        if not html or not html.strip():
            raise ValueError(f"{ticker}: Empty filing HTML")

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")

    if not html.strip():
        raise ValueError(f"{ticker}: Empty local filing")

    return {
        "ticker": ticker,
        "company_name": company.name,
        "cik": cik,
        "sector": sector,
        "fiscal_year": fiscal_year,
        "form": "10-K",
        "accession": accession,
        "filing_date": str(filing.filing_date),
        "report_period": str(filing.period_of_report),
        "source_url": filing.filing_url,
        "raw_path": path.as_posix(),
        "size_bytes": path.stat().st_size,
    }
