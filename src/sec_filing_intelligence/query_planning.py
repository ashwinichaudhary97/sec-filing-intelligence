import re
from dataclasses import dataclass
from itertools import product

from sec_filing_intelligence.scope import (
    AMBIGUOUS_TICKERS,
    COMPANY_ALIASES,
    RetrievalScope,
    extract_temporal_scope,
)


@dataclass(frozen=True)
class FocusedQuery:
    text: str
    scope: RetrievalScope
    candidate_limit: int


def focus_question(question, scope, target):
    text = question

    for ticker in scope.tickers:
        if ticker in target.tickers:
            continue

        for alias in sorted(COMPANY_ALIASES[ticker], key=len, reverse=True):
            text = re.sub(
                rf"(?<!\w){re.escape(alias)}(?!\w)",
                " ",
                text,
                flags=re.IGNORECASE,
            )

        pattern = (
            rf"(?:\${ticker}\b|\({ticker}\))"
            if ticker in AMBIGUOUS_TICKERS
            else rf"(?<!\w){ticker}(?!\w)"
        )

        text = re.sub(pattern, " ", text)

    for year in scope.fiscal_years:
        if year not in target.fiscal_years:
            text = re.sub(
                rf"(?<!\w)(?:FY\s*)?{year}(?!\w)",
                " ",
                text,
                flags=re.IGNORECASE,
            )

    text = re.sub(r"\s+", " ", text).strip()

    context = [COMPANY_ALIASES[ticker][0] for ticker in target.tickers]

    context.extend(f"FY{year}" for year in target.fiscal_years)

    return f"{' | '.join(context)}: {text}"


def plan_queries(question: str, candidate_limit: int = 50):
    if not question.strip():
        raise ValueError("Empty question")

    if candidate_limit < 1:
        raise ValueError("Invalid candidate limit")

    scope = extract_temporal_scope(question)

    ticker_groups = [(ticker,) for ticker in scope.tickers] or [()]
    year_groups = [(year,) for year in scope.fiscal_years] or [()]

    scopes = [
        RetrievalScope(tickers=tickers, fiscal_years=years)
        for tickers, years in product(ticker_groups, year_groups)
    ]

    if len(scopes) == 1 or len(scopes) > candidate_limit:
        return [FocusedQuery(question, scope, candidate_limit)]

    base, remainder = divmod(candidate_limit, len(scopes))

    return [
        FocusedQuery(
            text=focus_question(question, scope, target),
            scope=target,
            candidate_limit=base + int(index < remainder),
        )
        for index, target in enumerate(scopes)
    ]
