from unittest.mock import patch

import pytest

from sec_filing_intelligence.retrieval import (
    FilteredHybridRetriever,
    FinalRetriever,
    RerankedRetriever,
    TemporalHybridRetriever,
)


def test_final_candidate_depth():
    assert FinalRetriever.CANDIDATE_LIMIT == 50


def test_final_temporal_scope():
    scope = FinalRetriever.scope_extractor(
        "What were Apple's total net sales in FY2025?"
    )
    assert scope.tickers == ("AAPL",)
    assert scope.fiscal_years == (2025,)


def test_final_filtered_search():
    assert FinalRetriever.search is FilteredHybridRetriever.search
    assert issubclass(FinalRetriever, TemporalHybridRetriever)


def test_final_collection():
    with patch.object(RerankedRetriever, "__init__", return_value=None):
        retriever = FinalRetriever("url", "key", "config")
        assert retriever.collection == "sec_filings_v2"


def test_final_default_limit():
    retriever = FinalRetriever.__new__(FinalRetriever)

    with patch.object(RerankedRetriever, "retrieve") as retrieve:
        retriever.retrieve("Test question")
        retrieve.assert_called_once_with("Test question", limit=5)


@pytest.mark.parametrize("limit", [0, -1, 51])
def test_final_invalid_limit(limit):
    retriever = FinalRetriever.__new__(FinalRetriever)

    with pytest.raises(ValueError, match="Invalid retrieval limit"):
        retriever.retrieve("Test question", limit=limit)
