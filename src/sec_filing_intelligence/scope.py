import re
from dataclasses import dataclass

COMPANY_ALIASES = {
    "AAPL": ("Apple",),
    "MSFT": ("Microsoft",),
    "NVDA": ("NVIDIA",),
    "ORCL": ("Oracle",),
    "V": ("Visa",),
    "BAC": ("Bank of America",),
    "GS": ("Goldman Sachs",),
    "MS": ("Morgan Stanley",),
    "JNJ": ("Johnson & Johnson", "Johnson and Johnson", "J&J"),
    "PFE": ("Pfizer",),
    "MRK": ("Merck",),
    "ABBV": ("AbbVie",),
    "XOM": ("ExxonMobil", "Exxon Mobil", "Exxon"),
    "CVX": ("Chevron",),
    "EOG": ("EOG Resources",),
    "SLB": ("Schlumberger",),
    "AMZN": ("Amazon",),
    "WMT": ("Walmart", "Wal-Mart"),
    "COST": ("Costco",),
    "PG": ("Procter & Gamble", "Procter and Gamble", "P&G"),
}

AMBIGUOUS_TICKERS = {"V", "MS", "GS", "PG", "COST"}

YEAR = r"(?:19|20)\d{2}"
YEAR_LIST = rf"{YEAR}(?:\s*(?:,|and|&)\s*{YEAR})*"

FILING = r"(?:10[\s-]?K(?:s)?|annual reports?|annual filings?)"

FILING_PATTERNS = (
    rf"\b(?:FY\s*)?({YEAR_LIST})\s+{FILING}\b",
    rf"\b{FILING}\s+(?:for|of)\s+(?:FY\s*)?({YEAR_LIST})\b",
)


@dataclass(frozen=True)
class RetrievalScope:
    tickers: tuple[str, ...] = ()
    fiscal_years: tuple[int, ...] = ()


def extract_scope(question: str) -> RetrievalScope:
    tickers = set()

    for ticker, aliases in COMPANY_ALIASES.items():
        for alias in aliases:
            pattern = rf"(?<!\w){re.escape(alias)}(?!\w)"
            if re.search(pattern, question, flags=re.IGNORECASE):
                tickers.add(ticker)
                break

        if ticker in AMBIGUOUS_TICKERS:
            pattern = rf"(?:\${ticker}\b|\({ticker}\))"
        else:
            pattern = rf"(?<!\w){ticker}(?!\w)"

        if re.search(pattern, question):
            tickers.add(ticker)

    years = set()

    for pattern in FILING_PATTERNS:
        for match in re.finditer(pattern, question, re.IGNORECASE):
            years.update(int(year) for year in re.findall(YEAR, match.group(1)))

    mentioned_years = {int(year) for year in re.findall(rf"\b{YEAR}\b", question)}

    # Avoid restricting evidence when additional years are mentioned.
    if mentioned_years != years:
        years.clear()

    return RetrievalScope(
        tickers=tuple(sorted(tickers)),
        fiscal_years=tuple(sorted(years)),
    )


def extract_temporal_scope(question: str) -> RetrievalScope:
    """Extract company and requested fiscal-year constraints."""
    scope = extract_scope(question)

    if scope.fiscal_years:
        return scope

    years = tuple(
        sorted(
            {
                int(year)
                for year in re.findall(
                    r"(?<!\w)(?:FY\s*)?((?:19|20)\d{2})(?!\w)",
                    question,
                    flags=re.IGNORECASE,
                )
            }
        )
    )

    return RetrievalScope(
        tickers=scope.tickers,
        fiscal_years=years,
    )
