"""Tests for table normalization."""

from sec2md.models import Element

from sec_filing_intelligence.table_processing import normalize_table


def make_element(content: str, kind: str = "table") -> Element:
    return Element(
        id="sample-element",
        content=content,
        kind=kind,
        page_start=1,
        page_end=1,
    )


def test_normalize_table_preserves_context():
    context = "**Financial Statement**\n\n(In millions)"
    table = "| Metric | 2025 |\n| --- | --- |\n| Revenue | 100 |"

    original = make_element(f"{context}\n\n{table}")
    normalized, restored_context = normalize_table(original)

    assert normalized.content == table
    assert restored_context == context
    assert normalized.id == original.id
    assert normalized.page_start == original.page_start
    assert original.content == f"{context}\n\n{table}"


def test_table_without_context():
    table = "| Metric | 2025 |\n| --- | --- |\n| Revenue | 100 |"

    original = make_element(table)
    normalized, context = normalize_table(original)

    assert normalized.content == original.content
    assert context == ""


def test_nonstandard_table_remains_unchanged():
    original = make_element("Audit-related narrative.")

    normalized, context = normalize_table(original)

    assert normalized.content == original.content
    assert context == ""


def test_text_element_remains_unchanged():
    original = make_element("Business description.", kind="text")

    normalized, context = normalize_table(original)

    assert normalized.content == original.content
    assert context == ""


def test_restore_table_context():
    from sec_filing_intelligence.table_processing import restore_table_context

    context = "**Cash Flow Statement**\n\n(In millions)"

    fragment = "||2025|2024|\n|---|---|---|\n|...|...|\n|Net income|100|90|\n|...|...|"

    expected = f"{context}\n\n||2025|2024|\n|---|---|---|\n|Net income|100|90|"

    assert restore_table_context(fragment, context) == expected


def test_restore_without_context():
    from sec_filing_intelligence.table_processing import restore_table_context

    table = "|Metric|2025|\n|---|---|\n|Revenue|100|"

    assert restore_table_context(table, "") == table


def test_restore_preserves_financial_values():
    from sec_filing_intelligence.table_processing import restore_table_context

    table = "|Metric|2025|2024|\n|---|---|---|\n|Expenses|(100)|—|\n|Other|0|25|"

    assert restore_table_context(table, "") == table


def test_preceding_row_groups():
    from sec_filing_intelligence.table_processing import preceding_row_groups

    table = (
        "|Metric|2025|2024|\n"
        "|---|---|---|\n"
        "|Operating activities:|||\n"
        "|Net income|100|90|\n"
        "|Investing activities:|||\n"
        "|Other|(20)|(10)|\n"
        "|Financing activities:|||\n"
        "|Other|(30)|(25)|"
    )

    groups = preceding_row_groups(table)

    assert 0 not in groups
    assert groups[1] == "Operating activities:"
    assert groups[3] == "Investing activities:"
    assert groups[5] == "Financing activities:"


def test_non_heading_rows_are_not_groups():
    from sec_filing_intelligence.table_processing import preceding_row_groups

    table = "|Name|Title|\n|---|---|\n|Example Person||\n|Another Person|Director|"

    assert preceding_row_groups(table) == {}


def test_nonstandard_table_has_no_groups():
    from sec_filing_intelligence.table_processing import preceding_row_groups

    assert preceding_row_groups("Audit narrative.") == {}


def test_reporting_period_and_units_survive():
    from sec_filing_intelligence.table_processing import preceding_row_groups

    table = (
        "|Metric|Total|\n"
        "|---|---|\n"
        "|(Dollars in millions)|2025|\n"
        "|Allowance|100|\n"
        "||2024|\n"
        "|Allowance|90|"
    )

    groups = preceding_row_groups(table)

    assert "2025" in groups[1]
    assert "Dollars in millions" in groups[1]
    assert "2024" in groups[3]
    assert "2025" not in groups[3]
    assert "Dollars in millions" in groups[3]


def test_cash_flow_subsection_without_colon():
    from sec_filing_intelligence.table_processing import preceding_row_groups

    table = (
        "|Metric|2025|\n"
        "|---|---|\n"
        "|Other changes in assets and liabilities:||\n"
        "|Receivables|100|\n"
        "|Investing Activities||\n"
        "|Acquisitions|90|\n"
        "|Financing Activities||\n"
        "|Borrowings|80|"
    )

    groups = preceding_row_groups(table)

    assert groups[3] == "Investing Activities"
    assert groups[5] == "Financing Activities"


def test_signature_rows_are_not_column_headers():
    from sec_filing_intelligence.table_processing import preceding_row_groups

    table = (
        "|Signature|Title|Name|\n"
        "|---|---|---|\n"
        "|||Cesar Conde|\n"
        "|||Director|\n"
        "|Signature|Director|Another Person|"
    )

    assert preceding_row_groups(table) == {}


def test_new_period_does_not_inherit_previous_period():
    from sec_filing_intelligence.table_processing import preceding_row_groups

    table = (
        "|Metric|Total|\n"
        "|---|---|\n"
        "|(Dollars in millions)|2025|\n"
        "|Allowance|100|\n"
        "||2024|\n"
        "|Allowance|90|"
    )

    groups = preceding_row_groups(table)

    assert "2025" not in groups[2]
    assert "2024" in groups[3]
    assert "Dollars in millions" in groups[3]
