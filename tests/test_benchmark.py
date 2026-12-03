import json
from copy import deepcopy

import pytest

from sec_filing_intelligence.benchmark import (
    load_benchmark,
    validate_record,
)


@pytest.fixture
def record():
    return {
        "question_id": "DEV_001",
        "question": "What was the reported revenue?",
        "category": "single_source_numerical",
        "topic": "financial_performance",
        "difficulty": "easy",
        "evidence_type": "table",
        "adversarial_subtype": None,
        "answerable": True,
        "reference_answer": "Revenue was $100 million.",
        "gold_evidence": [
            {
                "unit_id": "U1",
                "locations": [
                    {
                        "accession": "0000320193-25-000079",
                        "section": "Item 8",
                        "source_element_ids": ["dummy_001"],
                        "text": "Revenue (USD millions): 100",
                        "page_range": [10, 10],
                    }
                ],
            }
        ],
        "expected_constraints": {
            "tickers": ["AAPL"],
            "fiscal_years": [2025],
        },
        "annotation_note": "Synthetic test record.",
    }


def test_valid_record(record):
    validate_record(record, "dev")


def test_alternative_evidence(record):
    unit = record["gold_evidence"][0]
    alternative = deepcopy(unit["locations"][0])
    alternative["source_element_ids"] = ["dummy_002"]
    alternative["section"] = "Item 7"
    unit["locations"].append(alternative)
    validate_record(record, "dev")


def test_unclassified_section(record):
    record["gold_evidence"][0]["locations"][0]["section"] = None
    validate_record(record, "dev")


def test_valid_unanswerable(record):
    record.update(
        category="unanswerable",
        answerable=False,
        reference_answer=None,
        evidence_type="none",
        adversarial_subtype="unanswerable",
        gold_evidence=[],
        annotation_note="Information was not disclosed.",
    )
    validate_record(record, "dev")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("question", ""),
        ("question_id", "TEST_001"),
        ("category", "invalid"),
        ("topic", "invalid"),
        ("difficulty", "invalid"),
        ("answerable", "true"),
        ("reference_answer", None),
        ("gold_evidence", []),
        ("evidence_type", "none"),
    ],
)
def test_invalid_record(record, field, value):
    record[field] = value
    with pytest.raises(ValueError):
        validate_record(record, "dev")


def test_duplicate_evidence_unit(record):
    record["gold_evidence"].append(deepcopy(record["gold_evidence"][0]))
    with pytest.raises(ValueError, match="Duplicate unit ID"):
        validate_record(record, "dev")


def test_invalid_page_range(record):
    record["gold_evidence"][0]["locations"][0]["page_range"] = [20, 10]
    with pytest.raises(ValueError, match="Invalid page range"):
        validate_record(record, "dev")


def test_load_benchmark(record, tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert load_benchmark(path, "dev") == [record]


def test_duplicate_question_id(record, tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text(
        (json.dumps(record) + "\n") * 2,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate question ID"):
        load_benchmark(path, "dev")


def test_duplicate_question(record, tmp_path):
    second = deepcopy(record)
    second["question_id"] = "DEV_002"

    path = tmp_path / "dev.jsonl"
    path.write_text(
        json.dumps(record) + "\n" + json.dumps(second) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate question"):
        load_benchmark(path, "dev")
