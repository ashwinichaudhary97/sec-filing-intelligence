"""Regression tests for tokenizer-aware overflow correction."""

from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from sec_filing_intelligence.overflow import OverflowSplitter


@pytest.fixture
def splitter():
    tokenizer = Tokenizer(
        WordLevel(
            vocab={
                "[UNK]": 0,
                "[CLS]": 1,
                "[SEP]": 2,
            },
            unk_token="[UNK]",
        )
    )

    tokenizer.pre_tokenizer = Whitespace()

    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[
            ("[CLS]", 1),
            ("[SEP]", 2),
        ],
    )

    tokenizer.no_truncation()
    tokenizer.no_padding()

    return OverflowSplitter(tokenizer, max_tokens=512)


PREFIX = "Example Company | EXM | FY2025\n\n...\n\n"


def assert_compliant(splitter, fragments):
    assert fragments

    for fragment in fragments:
        assert fragment.content.strip()
        assert fragment.embedding_text.startswith(PREFIX)
        assert splitter.count(fragment.embedding_text) <= 512


def test_special_tokens_counted(splitter):
    assert splitter.count("Annual revenue") == 4


def test_compliant_chunk_unchanged(splitter):
    content = "Revenue increased during the fiscal year."

    fragments = splitter.split_chunk(
        SimpleNamespace(
            content=content, embedding_text=PREFIX + content, has_table=False, blocks=[]
        )
    )

    assert len(fragments) == 1
    assert fragments[0].content == content
    assert fragments[0].embedding_text == PREFIX + content


def test_narrative_overflow(splitter):
    content = " ".join(f"Disclosure number {index}." for index in range(300))

    fragments = splitter.split_text(content, PREFIX)

    assert len(fragments) > 1
    assert_compliant(splitter, fragments)

    for index in range(300):
        sentence = f"Disclosure number {index}."

        assert any(sentence in fragment.content for fragment in fragments)


def test_financial_rows_preserved(splitter):
    rows = [f"| Revenue category {index} | {1000 + index} |" for index in range(100)]

    content = "\n".join(
        [
            "Amounts in millions of dollars",
            "| Metric | FY2025 |",
            "| --- | --- |",
            *rows,
        ]
    )

    fragments = splitter.split_table(content, PREFIX)

    assert_compliant(splitter, fragments)
    assert len(fragments) == len(rows)

    for row, fragment in zip(rows, fragments, strict=True):
        assert row in fragment.content
        assert "| Metric | FY2025 |" in fragment.content
        assert "Amounts in millions of dollars" in fragment.content


def test_oversized_table_cell(splitter):
    narrative = " ".join(f"Risk disclosure {index}." for index in range(250))

    content = (
        "Risk disclosures\n"
        "| Category | Description |\n"
        "| --- | --- |\n"
        f"| Operational risk | {narrative} |"
    )

    fragments = splitter.split_table(content, PREFIX)

    assert_compliant(splitter, fragments)

    description_fragments = [
        fragment
        for fragment in fragments
        if "Column: Description" in fragment.embedding_text
    ]

    assert len(description_fragments) > 1

    for fragment in description_fragments:
        assert "Row label: Operational risk" in (fragment.embedding_text)
        assert "Risk disclosures" in fragment.embedding_text

    for index in range(250):
        sentence = f"Risk disclosure {index}."

        assert any(sentence in fragment.content for fragment in description_fragments)


def test_header_only_table(splitter):
    cells = [
        " ".join(f"Column{column} disclosure {index}." for index in range(70))
        for column in range(1, 4)
    ]

    content = "| " + " | ".join(cells) + " |\n| --- | --- | --- |"

    fragments = splitter.split_table(content, PREFIX)

    assert_compliant(splitter, fragments)

    for index, cell in enumerate(cells, start=1):
        marker = f"Source table column: {index}\n"

        matching = [
            fragment for fragment in fragments if marker in fragment.embedding_text
        ]

        assert len(matching) == 1
        assert matching[0].content == cell


def test_mixed_blocks(splitter):
    narrative = " ".join(f"Business disclosure {index}." for index in range(200))

    table = "| Metric | FY2025 |\n| --- | --- |\n| Revenue | 12500 |"

    content = narrative + "\n\n" + table

    chunk = SimpleNamespace(
        content=content,
        embedding_text=PREFIX + content,
        has_table=True,
        blocks=[
            SimpleNamespace(
                content=narrative,
                block_type="Text",
            ),
            SimpleNamespace(
                content=table,
                block_type="Table",
            ),
        ],
    )

    fragments = splitter.split_chunk(chunk)

    assert_compliant(splitter, fragments)

    assert any(fragment.content == table for fragment in fragments)

    for index in range(200):
        sentence = f"Business disclosure {index}."

        assert any(sentence in fragment.content for fragment in fragments)


def test_ambiguous_columns_rejected(splitter):
    content = "| Metric | FY2025 |\n| --- | --- |\n| Revenue | 100 | 200 |"

    with pytest.raises(
        ValueError,
        match="Ambiguous table column alignment",
    ):
        splitter.split_table(content, PREFIX)


def test_invalid_embedding_structure_rejected(splitter):
    content = "Revenue disclosure. " * 300

    with pytest.raises(
        ValueError,
        match="Unexpected embedding text structure",
    ):
        splitter.split_chunk(
            SimpleNamespace(
                content=content,
                embedding_text=PREFIX + content + "Unexpected suffix",
                has_table=False,
                blocks=[],
            )
        )


def test_oversized_numeric_cell_rejected(splitter):
    numeric_value = " ".join(["123456"] * 600)

    content = f"| Metric | Amount |\n| --- | --- |\n| Revenue | {numeric_value} |"

    with pytest.raises(
        ValueError,
        match="Numeric cell cannot fit intact",
    ):
        splitter.split_table(content, PREFIX)
