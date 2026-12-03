import json
from collections import defaultdict
from pathlib import Path

from sec_filing_intelligence.benchmark import load_benchmark
from sec_filing_intelligence.evaluation import normalize, supports_location

ROOT = Path(__file__).resolve().parents[1]


def main():
    questions = load_benchmark(ROOT / "data/benchmark/dev.jsonl", "dev")

    analysis = json.loads(
        (ROOT / "results/retrieval_failure_analysis_v1.json").read_text(
            encoding="utf-8"
        )
    )

    missing = {tuple(item) for item in analysis["unavailable_evidence_units"]}

    if not missing:
        raise RuntimeError("No unavailable evidence units found")

    targets = [
        (q, unit)
        for q in questions
        for unit in q["gold_evidence"]
        if (q["question_id"], unit["unit_id"]) in missing
    ]

    if len(targets) != len(missing):
        raise RuntimeError("Evidence unit mismatch")

    accessions = {loc["accession"] for _, unit in targets for loc in unit["locations"]}

    chunks = defaultdict(list)

    with (ROOT / "data/processed/corpus_v1/chunks.jsonl").open(
        encoding="utf-8"
    ) as stream:
        for line in stream:
            chunk = json.loads(line)

            if chunk["accession"] in accessions:
                chunks[chunk["accession"]].append(chunk)

    report = []

    for question, unit in targets:
        item = {
            "question_id": question["question_id"],
            "question": question["question"],
            "reference_answer": question["reference_answer"],
            "unit_id": unit["unit_id"],
            "locations": [],
        }

        for loc in unit["locations"]:
            accession = loc["accession"]
            source_ids = set(loc["source_element_ids"])

            parsed_path = ROOT / "data/processed/corpus_v1/parsed" / f"{accession}.json"

            document = json.loads(parsed_path.read_text(encoding="utf-8"))

            elements = {
                element["id"]: element
                for page in document["pages"]
                for element in page["elements"]
            }

            source_elements = [
                {
                    "id": element_id,
                    "kind": elements[element_id]["kind"],
                    "content": elements[element_id]["content"],
                }
                for element_id in loc["source_element_ids"]
                if element_id in elements
            ]

            candidates = []

            for chunk in chunks[accession]:
                shared = source_ids.intersection(chunk["source_element_ids"])

                if not shared:
                    continue

                candidates.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "shared_source_ids": sorted(shared),
                        "actual_tokens": chunk["actual_tokens"],
                        "overflow_corrected": chunk["overflow_corrected"],
                        "content": chunk["content"],
                        "strict_match": supports_location(chunk, loc),
                    }
                )

            gold = normalize(loc["text"])

            source_match = any(
                gold in normalize(element["content"]) for element in source_elements
            )

            location_report = {
                "accession": accession,
                "gold_text": loc["text"],
                "missing_source_ids": sorted(source_ids.difference(elements)),
                "exact_match_in_source_element": source_match,
                "source_elements": source_elements,
                "candidate_chunks": candidates,
            }

            item["locations"].append(location_report)

        report.append(item)

        print("\n" + "=" * 70)
        print(item["question_id"], item["unit_id"])
        print(item["question"])
        print("Reference answer:", item["reference_answer"])

        for loc in item["locations"]:
            print("\nAccession:", loc["accession"])
            print("Gold evidence:", loc["gold_text"])
            print("Missing source IDs:", loc["missing_source_ids"])
            print(
                "Exact match in source element:",
                loc["exact_match_in_source_element"],
            )
            print("Candidate chunks:", len(loc["candidate_chunks"]))

            for element in loc["source_elements"]:
                print("\nSOURCE ELEMENT:", element["id"])
                print(element["content"])

            for chunk in loc["candidate_chunks"]:
                print("\nCHUNK:", chunk["chunk_id"])
                print("Overflow corrected:", chunk["overflow_corrected"])
                print("Strict match:", chunk["strict_match"])
                print(chunk["content"])

    output = (
        ROOT / "data/processed/evaluation" / "unavailable_evidence_inspection_v1.json"
    )

    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nInspected evidence units:", len(report))
    print("Saved:", output)
    print("EVIDENCE INSPECTION COMPLETED")


if __name__ == "__main__":
    main()
