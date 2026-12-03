import pytest

from sec_filing_intelligence.evaluation import (
    evaluate_question,
    normalize,
    supports_location,
)


def location(text="Revenue was $100 million."):
    return {
        "accession": "filing-1",
        "source_element_ids": ["element-1"],
        "text": text,
    }


def result(rank=1, text="Revenue was $100 million."):
    return {
        "rank": rank,
        "payload": {
            "accession": "filing-1",
            "source_element_ids": ["element-1"],
            "content": text,
        },
    }


def question(*units):
    return {
        "answerable": True,
        "gold_evidence": [
            {"unit_id": f"U{i}", "locations": locations}
            for i, locations in enumerate(units, start=1)
        ],
    }


def test_normalization():
    assert normalize(" Revenue \n WAS  $100 ") == "revenue was $100"


def test_exact_evidence():
    assert supports_location(result()["payload"], location())


def test_wrong_accession():
    payload = result()["payload"]
    payload["accession"] = "filing-2"
    assert not supports_location(payload, location())


def test_wrong_source_element():
    payload = result()["payload"]
    payload["source_element_ids"] = ["element-2"]
    assert not supports_location(payload, location())


def test_wrong_value():
    payload = result(text="Revenue was $200 million.")["payload"]
    assert not supports_location(payload, location())


def test_parent_content_not_counted():
    payload = result(text="Unrelated text.")["payload"]
    payload["parent_content"] = location()["text"]
    assert not supports_location(payload, location())


def test_complete_evidence():
    scores = evaluate_question(question([location()]), [result(rank=2)])
    assert scores["recall_at_5"] == 1.0
    assert scores["recall_at_10"] == 1.0
    assert scores["mrr_at_10"] == 0.5
    assert scores["complete_evidence_at_5"] == 1.0


def test_partial_evidence():
    scores = evaluate_question(
        question([location()], [location("Operating income.")]),
        [result()],
    )
    assert scores["recall_at_5"] == 0.5
    assert scores["complete_evidence_at_5"] == 0.0


def test_rank_cutoffs():
    scores = evaluate_question(question([location()]), [result(rank=7)])
    assert scores["recall_at_5"] == 0.0
    assert scores["recall_at_10"] == 1.0
    assert scores["mrr_at_10"] == pytest.approx(1 / 7)


def test_alternative_locations():
    scores = evaluate_question(
        question([location("Alternative text."), location()]),
        [result()],
    )
    assert scores["recall_at_5"] == 1.0


def test_duplicate_matches():
    scores = evaluate_question(
        question([location()]),
        [result(rank=1), result(rank=2)],
    )
    assert scores["recall_at_5"] == 1.0
    assert scores["matched_evidence_ranks"] == {"U1": 1}


def test_no_matching_evidence():
    scores = evaluate_question(question([location()]), [result(text="Unrelated.")])
    assert scores["recall_at_5"] == 0.0
    assert scores["recall_at_10"] == 0.0
    assert scores["mrr_at_10"] == 0.0


def test_unanswerable_excluded():
    assert evaluate_question({"answerable": False}, []) is None


def test_markdown_table_spacing():
    from sec_filing_intelligence.evaluation import normalize

    gold = "| Revenue | 1,250 | (300) |"
    chunk = "|Revenue|1,250|(300)|"

    assert normalize(gold) == normalize(chunk)


def test_table_values_and_signs_preserved():
    from sec_filing_intelligence.evaluation import normalize

    original = normalize("| Revenue | 1,250 | (300) |")

    assert original != normalize("|Revenue|1,250|300|")
    assert original != normalize("|Revenue|1,251|(300)|")
    assert original != normalize("|Revenue|(300)|1,250|")
    assert original != normalize("|Revenue|1,250||(300)|")
