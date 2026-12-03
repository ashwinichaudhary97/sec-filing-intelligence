"""Validate financial RAG benchmark records."""

import json
import re
from pathlib import Path

CATEGORIES = {
    "single_source_narrative",
    "single_source_numerical",
    "cross_year",
    "cross_company",
    "multi_section",
    "calculation",
    "unanswerable",
}

TOPICS = {
    "business",
    "risk_factors",
    "financial_performance",
    "financial_position",
    "cash_flow",
    "accounting",
    "mda",
    "capital_allocation",
}

REQUIRED_FIELDS = {
    "question_id",
    "question",
    "category",
    "topic",
    "difficulty",
    "evidence_type",
    "adversarial_subtype",
    "answerable",
    "reference_answer",
    "gold_evidence",
    "expected_constraints",
    "annotation_note",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def nonempty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_record(record: dict, split: str) -> None:
    require(split in {"dev", "test"}, "Invalid split")
    require(isinstance(record, dict), "Expected JSON object")
    require(set(record) == REQUIRED_FIELDS, "Invalid record fields")

    question_id = record["question_id"]

    require(
        isinstance(question_id, str)
        and re.fullmatch(rf"{split.upper()}_[0-9]{{3}}", question_id) is not None,
        "Invalid question ID",
    )
    require(nonempty_text(record["question"]), "Empty question")
    require(record["category"] in CATEGORIES, "Invalid category")
    require(record["topic"] in TOPICS, "Invalid topic")
    require(
        record["difficulty"] in {"easy", "medium", "hard"},
        "Invalid difficulty",
    )
    require(
        record["evidence_type"] in {"text", "table", "mixed", "none"},
        "Invalid evidence type",
    )
    require(
        record["adversarial_subtype"] in {None, "near_miss", "unanswerable"},
        "Invalid adversarial subtype",
    )
    require(
        type(record["answerable"]) is bool,
        "Answerable must be boolean",
    )
    require(
        isinstance(record["annotation_note"], str),
        "Invalid annotation note",
    )

    evidence = record["gold_evidence"]
    require(isinstance(evidence, list), "Invalid evidence list")

    if record["answerable"]:
        require(
            nonempty_text(record["reference_answer"]),
            "Missing reference answer",
        )
        require(bool(evidence), "Missing gold evidence")
        require(
            record["category"] != "unanswerable",
            "Inconsistent category",
        )
        require(
            record["evidence_type"] != "none",
            "Missing evidence type",
        )
        require(
            record["adversarial_subtype"] != "unanswerable",
            "Inconsistent adversarial subtype",
        )
    else:
        require(
            record["reference_answer"] is None,
            "Unanswerable reference answer must be null",
        )
        require(not evidence, "Unexpected gold evidence")
        require(
            record["category"] == "unanswerable",
            "Incorrect unanswerable category",
        )
        require(
            record["evidence_type"] == "none",
            "Incorrect unanswerable evidence type",
        )
        require(
            record["adversarial_subtype"] == "unanswerable",
            "Incorrect adversarial subtype",
        )
        require(
            nonempty_text(record["annotation_note"]),
            "Missing unanswerability explanation",
        )

    unit_ids = set()

    for unit in evidence:
        require(
            isinstance(unit, dict) and set(unit) == {"unit_id", "locations"},
            "Invalid evidence unit",
        )
        unit_id = unit["unit_id"]

        require(nonempty_text(unit_id), "Missing unit ID")
        require(unit_id not in unit_ids, "Duplicate unit ID")
        unit_ids.add(unit_id)

        locations = unit["locations"]
        require(
            isinstance(locations, list) and bool(locations),
            "Missing evidence locations",
        )

        for location in locations:
            validate_location(location)

    constraints = record["expected_constraints"]

    require(
        isinstance(constraints, dict)
        and set(constraints) == {"tickers", "fiscal_years"},
        "Invalid expected constraints",
    )

    tickers = constraints["tickers"]
    years = constraints["fiscal_years"]

    require(
        isinstance(tickers, list)
        and all(
            nonempty_text(ticker) and ticker == ticker.upper() for ticker in tickers
        ),
        "Invalid ticker constraints",
    )
    require(
        len(tickers) == len(set(tickers)),
        "Duplicate ticker constraints",
    )
    require(
        isinstance(years, list)
        and all(type(year) is int and 1900 <= year <= 2100 for year in years),
        "Invalid fiscal year constraints",
    )
    require(
        len(years) == len(set(years)),
        "Duplicate fiscal year constraints",
    )


def validate_location(location: dict) -> None:
    require(
        isinstance(location, dict)
        and set(location)
        == {
            "accession",
            "section",
            "source_element_ids",
            "text",
            "page_range",
        },
        "Invalid evidence location",
    )

    accession = location["accession"]

    require(
        isinstance(accession, str)
        and re.fullmatch(r"[0-9]{10}-[0-9]{2}-[0-9]{6}", accession) is not None,
        "Invalid accession",
    )
    require(
        location["section"] is None or nonempty_text(location["section"]),
        "Invalid section",
    )

    element_ids = location["source_element_ids"]

    require(
        isinstance(element_ids, list)
        and bool(element_ids)
        and all(nonempty_text(value) for value in element_ids),
        "Invalid source element IDs",
    )
    require(
        len(element_ids) == len(set(element_ids)),
        "Duplicate source element IDs",
    )
    require(nonempty_text(location["text"]), "Empty evidence text")

    pages = location["page_range"]

    require(
        isinstance(pages, list)
        and len(pages) == 2
        and all(type(page) is int and page >= 0 for page in pages)
        and pages[0] <= pages[1],
        "Invalid page range",
    )


def load_benchmark(path: Path, split: str) -> list[dict]:
    records = []
    question_ids = set()
    questions = set()

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                validate_record(record, split)

                question_id = record["question_id"]
                question = " ".join(record["question"].casefold().split())

                require(
                    question_id not in question_ids,
                    "Duplicate question ID",
                )
                require(
                    question not in questions,
                    "Duplicate question",
                )
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc

            question_ids.add(question_id)
            questions.add(question)
            records.append(record)

    require(bool(records), "Empty benchmark")
    return records
