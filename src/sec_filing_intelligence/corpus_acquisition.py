"""Acquire the configured corpus and save its manifest."""

import hashlib
import json
import tomllib
from pathlib import Path

from sec_filing_intelligence.filing_acquisition import acquire_filing


def acquire_corpus(
    config_path: Path,
    raw_dir: Path,
    manifest_path: Path,
) -> list[dict]:
    """Acquire configured filings and record their metadata."""
    with config_path.open("rb") as file:
        config = tomllib.load(file)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    failures = []

    total = sum(len(accessions) for accessions in config["accessions"].values())

    for sector, tickers in config["sectors"].items():
        for ticker in tickers:
            cik = config["ciks"][ticker]

            for year, accession in zip(
                config["fiscal_years"],
                config["accessions"][ticker],
                strict=True,
            ):
                try:
                    record = acquire_filing(
                        ticker=ticker,
                        cik=cik,
                        fiscal_year=year,
                        accession=accession,
                        sector=sector,
                        raw_dir=raw_dir,
                    )

                    path = Path(record["raw_path"])

                    with path.open("rb") as file:
                        record["sha256"] = hashlib.file_digest(
                            file, "sha256"
                        ).hexdigest()

                    records.append(record)

                    temporary = manifest_path.with_suffix(".tmp")

                    temporary.write_text(
                        json.dumps(records, indent=2) + "\n",
                        encoding="utf-8",
                    )

                    temporary.replace(manifest_path)

                    print(
                        f"[{len(records)}/{total}] {ticker} FY{year} | PASS",
                        flush=True,
                    )

                except Exception as exc:
                    failures.append((ticker, year, str(exc)))

                    print(
                        f"{ticker} FY{year} | FAIL | {exc}",
                        flush=True,
                    )

    print("\n--- Acquisition summary ---")
    print("Expected:", total)
    print("Acquired:", len(records))
    print("Failed:", len(failures))

    if failures:
        for ticker, year, error in failures:
            print(f"{ticker} FY{year}: {error}")

        raise RuntimeError("Corpus acquisition incomplete")

    if len(records) != total:
        raise RuntimeError("Manifest count mismatch")

    if len({record["accession"] for record in records}) != total:
        raise RuntimeError("Duplicate manifest accessions")

    return records
