import pytest

from sec_filing_intelligence.scope import extract_temporal_scope


@pytest.mark.parametrize(
    ("question", "tickers", "years"),
    [
        (
            "What was Apple's revenue in FY2025?",
            ("AAPL",),
            (2025,),
        ),
        (
            "Compare Microsoft's revenue in 2023 and 2025.",
            ("MSFT",),
            (2023, 2025),
        ),
        (
            "Compare Amazon and Oracle in FY2024.",
            ("AMZN", "ORCL"),
            (2024,),
        ),
        (
            "What was Pfizer's operating cash flow in FY 2025?",
            ("PFE",),
            (2025,),
        ),
        (
            "Summarize Walmart's business strategy.",
            ("WMT",),
            (),
        ),
        (
            "Summarize Apple's 2025 10-K.",
            ("AAPL",),
            (2025,),
        ),
        (
            "What was Apple's revenue in FY2022?",
            ("AAPL",),
            (2022,),
        ),
        (
            "What was NVIDIA's revenue between FY2023 and FY2025?",
            ("NVDA",),
            (2023, 2025),
        ),
    ],
)
def test_temporal_scope(question, tickers, years):
    scope = extract_temporal_scope(question)

    assert set(scope.tickers) == set(tickers)
    assert scope.fiscal_years == years
