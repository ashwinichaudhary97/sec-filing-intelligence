import re
import unicodedata


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r" *\| *", "|", re.sub(r"\s+", " ", text).strip())


def supports_location(payload, location):
    if payload["accession"] != location["accession"]:
        return False

    if not set(payload["source_element_ids"]).intersection(
        location["source_element_ids"]
    ):
        return False

    evidence = normalize(location["text"])
    content = normalize(payload["content"])

    return bool(evidence) and evidence in content


def evaluate_question(question, results):
    if not question["answerable"]:
        return None

    units = question["gold_evidence"]

    if not units:
        raise ValueError("Answerable question has no evidence")

    first_ranks = {}

    for unit in units:
        for result in results:
            if any(
                supports_location(result["payload"], location)
                for location in unit["locations"]
            ):
                first_ranks[unit["unit_id"]] = result["rank"]
                break

    hits5 = sum(rank <= 5 for rank in first_ranks.values())
    hits10 = sum(rank <= 10 for rank in first_ranks.values())

    return {
        "recall_at_5": hits5 / len(units),
        "recall_at_10": hits10 / len(units),
        "mrr_at_10": (1 / min(first_ranks.values()) if first_ranks else 0.0),
        "complete_evidence_at_5": float(hits5 == len(units)),
        "matched_evidence_ranks": first_ranks,
    }
