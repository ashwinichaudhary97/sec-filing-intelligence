import pytest

from sec_filing_intelligence.scope import (
    RetrievalScope,
    extract_scope,
)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "What was Apple's revenue in FY2025?",
            RetrievalScope(("AAPL",)),
        ),
        (
            "Compare Microsoft and NVIDIA.",
            RetrievalScope(("MSFT", "NVDA")),
        ),
        (
            "Summarize ExxonMobil's 2024 10-K.",
            RetrievalScope(("XOM",), (2024,)),
        ),
        (
            "Compare Apple's 2023 and 2025 annual reports.",
            RetrievalScope(("AAPL",), (2023, 2025)),
        ),
        (
            "What did Pfizer report in its 10-K for 2025?",
            RetrievalScope(("PFE",), (2025,)),
        ),
        (
            "What are common cybersecurity risks?",
            RetrievalScope(),
        ),
        (
            "What was the COST of production?",
            RetrievalScope(),
        ),
        (
            "Compare Visa and Morgan Stanley.",
            RetrievalScope(("MS", "V")),
        ),
        (
            "Compare $COST and $PG.",
            RetrievalScope(("COST", "PG")),
        ),
        (
            "Compare J&J and Procter & Gamble.",
            RetrievalScope(("JNJ", "PG")),
        ),
        (
            "What did AAPL report?",
            RetrievalScope(("AAPL",)),
        ),
        (
            "Compare Amazon revenue in 2023 and 2025.",
            RetrievalScope(("AMZN",)),
        ),
        (
            "What was Apple's 2023 revenue in its 2025 10-K?",
            RetrievalScope(("AAPL",)),
        ),
        (
            "Summarize Apple's 2022 annual report.",
            RetrievalScope(("AAPL",), (2022,)),
        ),
    ],
)
def test_extract_scope(question, expected):
    assert extract_scope(question) == expected
