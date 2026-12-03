import pytest

from sec_filing_intelligence.query_planning import plan_queries


def test_single_scope_preserved():
    question = "What was Apple's revenue in FY2025?"
    plans = plan_queries(question)

    assert len(plans) == 1
    assert plans[0].text == question
    assert plans[0].scope.tickers == ("AAPL",)
    assert plans[0].scope.fiscal_years == (2025,)
    assert plans[0].candidate_limit == 50


def test_company_comparison():
    plans = plan_queries("Compare Apple and Microsoft revenue in FY2024.")

    assert len(plans) == 2

    apple, microsoft = plans

    assert apple.scope.tickers == ("AAPL",)
    assert microsoft.scope.tickers == ("MSFT",)
    assert "Microsoft" not in apple.text
    assert "Apple" not in microsoft.text

    for plan in plans:
        assert "revenue" in plan.text
        assert plan.scope.fiscal_years == (2024,)
        assert plan.candidate_limit == 25


def test_year_comparison():
    plans = plan_queries("How did Apple's revenue change from FY2023 to FY2025?")

    assert len(plans) == 2
    assert plans[0].scope.fiscal_years == (2023,)
    assert plans[1].scope.fiscal_years == (2025,)
    assert "2025" not in plans[0].text
    assert "2023" not in plans[1].text


def test_multiple_companies_and_years():
    plans = plan_queries("Compare Apple and Microsoft revenue in 2023 and 2025.")

    assert len(plans) == 4
    assert len({plan.scope for plan in plans}) == 4
    assert sum(plan.candidate_limit for plan in plans) == 50
    assert sorted(plan.candidate_limit for plan in plans) == [12, 12, 13, 13]


def test_no_scope_preserved():
    question = "What are the principal financial risks?"
    plans = plan_queries(question)

    assert len(plans) == 1
    assert plans[0].text == question
    assert plans[0].candidate_limit == 50


def test_insufficient_budget_fallback():
    question = "Compare Apple and Microsoft revenue."
    plans = plan_queries(question, candidate_limit=1)

    assert len(plans) == 1
    assert plans[0].text == question
    assert plans[0].candidate_limit == 1


@pytest.mark.parametrize("question, budget", [("", 50), ("Revenue", 0)])
def test_invalid_input(question, budget):
    with pytest.raises(ValueError):
        plan_queries(question, budget)
