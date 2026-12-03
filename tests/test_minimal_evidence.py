"""Regression tests for conservative table matching."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "minimal_eval",
    Path(__file__).resolve().parents[1] / "scripts/evaluate_minimal_evidence.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

HEADER = "| Millions | 2025 | 2024 |"
TARGET = "| Operating cash | (10) | 20 |"
SEP = "| --- | --- | --- |"
LOCATION = {
    "text": "\n".join([HEADER, SEP, "| Other | 1 | 2 |", TARGET]),
    "required_spans": [HEADER, TARGET],
    "matching_mode": "ordered_same_table_rows",
    "accession": "a",
    "source_element_ids": ["e"],
}
TABLE = "\n".join([HEADER, SEP, TARGET])


def test_omitted_unrelated_row():
    assert module.matches(TABLE, LOCATION)


@pytest.mark.parametrize(
    "content",
    [
        TABLE.replace("2025", "2023"),
        TABLE.replace("(10)", "10"),
        TABLE.replace("(10)", "(11)"),
        TABLE.replace("Millions", "Billions"),
        TABLE.replace("Operating cash", "Investing cash"),
        TABLE.replace("(10) | 20", "20 | (10)"),
        TABLE.replace(TARGET, "\n" + HEADER + "\n" + SEP + "\n" + TARGET)
        .replace(HEADER, "| Millions | 2023 | 2024 |", 1)
        .replace(HEADER, "| Billions | 2025 | 2024 |"),
        HEADER + "\n" + SEP + "\n\nUnrelated\n" + TARGET,
    ],
)
def test_reject_wrong_evidence(content):
    assert not module.matches(content, LOCATION)


def test_provenance():
    payload = {"accession": "a", "source_element_ids": ["e"], "content": TABLE}
    assert module.supports(payload, LOCATION)
    assert not module.supports(dict(payload, accession="b"), LOCATION)
    assert not module.supports(dict(payload, source_element_ids=["x"]), LOCATION)


def test_context():
    location = dict(LOCATION, required_spans=["Cash flows", HEADER, TARGET])
    assert module.matches("Cash flows\n\n" + TABLE, location)
    assert not module.matches("Cash flows\nOther table\n" + TABLE, location)
